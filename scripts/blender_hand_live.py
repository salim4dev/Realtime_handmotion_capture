import bpy, socket, json, math, traceback
from mathutils import Vector, Matrix, Quaternion

# ================= SETTINGS =================
RUN = True               # True = start ; False = stop (then run the script)
HOST, PORT = "127.0.0.1", 9000
ARM_NAME = "Hand_Right"
MIRROR = False           # use the same value that works with the video file
MUTE_CONSTRAINTS = True  # mutes Copy Rotation / IK on the finger bones
MIN_CUTOFF = 1.0         # lower = smoother when the hand is still
BETA = 8.0               # higher = less lag when the hand moves fast
INTERVAL = 1 / 60        # how often Blender checks for new data (seconds)
RECORD = False           # True = also records keyframes while running
VIEWPORT_MULTIRES = 0    # viewport level of Multires during live (None = untouched)

FINGERS = {
    "thumb":  ["Bone.021", "Bone.017", "Bone.018", "Bone.019"],
    "index":  ["Bone.012", "Bone",     "Bone.001", "Bone.002"],
    "middle": ["Bone.013", "Bone.003", "Bone.004", "Bone.005"],
    "ring":   ["Bone.014", "Bone.006", "Bone.007", "Bone.008"],
    "pinky":  ["Bone.015", "Bone.009", "Bone.010", "Bone.011"],
}
LANDMARKS = {
    "thumb":  [0, 1, 2, 3, 4],
    "index":  [0, 5, 6, 7, 8],
    "middle": [0, 9, 10, 11, 12],
    "ring":   [0, 13, 14, 15, 16],
    "pinky":  [0, 17, 18, 19, 20],
}
RIGID = {"Bone.012", "Bone.013", "Bone.014", "Bone.015"}   # follow the palm
# ============================================

ns = bpy.app.driver_namespace
state = {}

def stop():
    try:
        if state.get("timer"):
            bpy.app.timers.unregister(state["timer"])
    except ValueError:
        pass
    if state.get("sock"):
        state["sock"].close()
    for mod, level in state.get("multires", []):
        try:
            mod.levels = level
        except ReferenceError:
            pass
    ns.pop("hand_realtime_stop", None)
    print("Hand real-time: stopped.")

# stop a previous run (re-running the script must never leave a socket open)
previous = ns.get("hand_realtime_stop")
if previous:
    previous()

class OneEuro:
    """Causal low-pass filter: smooth when still, reactive when moving fast."""
    def __init__(self, min_cutoff, beta, d_cutoff=1.0):
        self.mc, self.beta, self.dc = min_cutoff, beta, d_cutoff
        self.t = None

    @staticmethod
    def _alpha(dt, cutoff):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, t, x):
        if self.t is None:
            self.t, self.x, self.dx = t, x.copy(), Vector((0, 0, 0))
            return x.copy()
        dt = max(t - self.t, 1e-3)
        self.dx = self.dx + self._alpha(dt, self.dc) * ((x - self.x) / dt - self.dx)
        cutoff = self.mc + self.beta * self.dx.length
        self.x = self.x + self._alpha(dt, cutoff) * (x - self.x)
        self.t = t
        return self.x.copy()

def start():
    rig = bpy.data.objects.get(ARM_NAME)
    if rig is None or rig.type != "ARMATURE":
        raise Exception("Armature not found: " + ARM_NAME)
    arm = rig.data
    pose = rig.pose.bones
    scene = bpy.context.scene

    ALL = [n for names in FINGERS.values() for n in names]
    missing = [n for n in ALL if n not in arm.bones]
    if missing:
        raise Exception("Bones not found: " + ", ".join(missing))
    AIMED = [n for n in ALL if n not in RIGID]

    # ---- rest pose data (computed once) ----
    rest = {b.name: b.matrix_local.copy() for b in arm.bones}
    par, rel = {}, {}
    for n in ALL:
        b = arm.bones[n]
        par[n] = b.parent.name if b.parent else None
        rel[n] = rest[par[n]].inverted() @ rest[n] if par[n] else rest[n].copy()

    meta = ["Bone.012", "Bone.013", "Bone.014", "Bone.015"]
    wrist_r = sum((Vector(arm.bones[n].head_local) for n in meta), Vector()) / 4
    mcp_r = sum((Vector(arm.bones[n].tail_local) for n in meta), Vector()) / 4
    u_r = (mcp_r - wrist_r).normalized()
    v_r = Vector(arm.bones["Bone.015"].tail_local) - Vector(arm.bones["Bone.012"].tail_local)
    v_r = (v_r - v_r.dot(u_r) * u_r).normalized()
    n_r = u_r.cross(v_r)

    # ---- bones: neutral pose, constraints, animation data ----
    for n in ALL:
        pb = pose[n]
        for c in pb.constraints:
            if c.type in {"COPY_ROTATION", "IK"}:
                c.mute = MUTE_CONSTRAINTS
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.location = (0, 0, 0)
        pb.scale = (1, 1, 1)

    rig.animation_data_create()
    if rig.animation_data.action is not None:
        # an existing action would overwrite the live pose on any frame change
        rig.animation_data.action.use_fake_user = True
        rig.animation_data.action = None
    if RECORD:
        rig.animation_data.action = bpy.data.actions.new("Hand_Live")

    # ---- lighter viewport during the live session ----
    state["multires"] = []
    if VIEWPORT_MULTIRES is not None:
        for o in bpy.data.objects:
            if o.type == "MESH" and o.parent == rig:
                for m in o.modifiers:
                    if m.type == "MULTIRES":
                        state["multires"].append((m, m.levels))
                        m.levels = min(m.levels, VIEWPORT_MULTIRES)

    filters = [OneEuro(MIN_CUTOFF, BETA) for _ in range(21)]
    prev_q = {}
    info = {"count": 0, "t0": None, "last_frame": None, "err": False}

    def palm_frame(P):
        mcp = (P[5] + P[9] + P[13] + P[17]) / 4
        u = (mcp - P[0]).normalized()
        v = P[17] - P[5]
        v = (v - v.dot(u) * u).normalized()
        return u, v, u.cross(v)

    def to_rig(d, fr):
        u, v, n = fr
        lx, ly, lz = d.dot(u), d.dot(v), d.dot(n)
        if MIRROR:
            lz = -lz
        return (u_r * lx + v_r * ly + n_r * lz).normalized()

    def apply(msg):
        t = msg["t"]
        flat = msg["p"]
        P = [filters[i](t, Vector(flat[3 * i:3 * i + 3])) for i in range(21)]
        fr = palm_frame(P)

        posed = {}
        quats = {}
        for finger, names in FINGERS.items():
            ids = LANDMARKS[finger]
            for k, name in enumerate(names):
                p = par[name]
                if p is None:
                    Mp = Matrix.Identity(4)
                else:
                    Mp = posed.get(p, rest[p])
                Mi = Mp @ rel[name]                      # pose matrix if the bone were not rotated
                Mi3 = Mi.to_3x3()
                if name in RIGID:
                    posed[name] = Mi
                    continue
                seg = P[ids[k + 1]] - P[ids[k]]
                if seg.length < 1e-6:
                    posed[name] = Mi
                    quats[name] = Quaternion((1, 0, 0, 0))
                    continue
                cur = (Mi3 @ Vector((0, 1, 0))).normalized()
                Q = cur.rotation_difference(to_rig(seg, fr))
                M3 = Q.to_matrix() @ Mi3
                q = (Mi3.inverted() @ M3).to_quaternion()
                posed[name] = Matrix.Translation(Mi.translation) @ M3.to_4x4()
                quats[name] = q

        for name, q in quats.items():
            if name in prev_q and q.dot(prev_q[name]) < 0:
                q.negate()                               # avoid sign flips
            prev_q[name] = q
            pose[name].rotation_quaternion = q

        if RECORD:
            if info["t0"] is None:
                info["t0"] = t
            frame = 1 + int(round((t - info["t0"]) * scene.render.fps))
            if frame != info["last_frame"]:
                for name in AIMED:
                    pose[name].keyframe_insert("rotation_quaternion", frame=frame, group=name)
                info["last_frame"] = frame
                scene.frame_end = max(scene.frame_end, frame)

        for w in bpy.context.window_manager.windows:
            for a in w.screen.areas:
                if a.type == "VIEW_3D":
                    a.tag_redraw()

    # ---- UDP socket (non blocking) ----
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((HOST, PORT))
    sock.setblocking(False)
    state["sock"] = sock

    def tick():
        last = None
        while True:                                       # keep only the most recent packet
            try:
                last, _ = sock.recvfrom(65535)
            except (BlockingIOError, OSError):
                break
        if last is not None:
            try:
                apply(json.loads(last))
                info["count"] += 1
            except Exception:
                if not info["err"]:
                    info["err"] = True
                    traceback.print_exc()
        return INTERVAL

    state["timer"] = tick
    bpy.app.timers.register(tick, first_interval=0.1)
    ns["hand_realtime_stop"] = stop
    print("Hand real-time: listening on %s:%d (RUN = False to stop)" % (HOST, PORT))

if RUN:
    start()
else:
    print("Hand real-time: nothing running.")