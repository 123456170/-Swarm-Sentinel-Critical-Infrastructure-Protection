"""
Autonomous Multi-Drone Surveillance Swarm — Critical Infrastructure Protection
================================================================================
Live simulation + ground-station dashboard.

This app simulates (in real time, inside Streamlit's session state) a 3-5 drone
autonomous swarm patrolling a critical-infrastructure site:
  - Decentralized coordination + target hand-off between coverage zones
  - Onboard "edge inference" detections (person / vehicle / tool-near-equipment)
  - GPS-spoofing detector (GNSS vs. visual-odometry/INS cross-check)
  - RF-link jamming detector (packet loss / RSSI degradation) -> auto RTH
  - TLS/AES-256 encrypted C2 + mutual-auth handshake status panel
  - Fused geospatial threat map with historical track playback
  - Threat-model / security architecture report tab

No hardware, no API keys required. Everything below the "Edge Inference Pipeline"
section describing YOLOv8n deployment is a faithful architectural simulation —
clearly labeled as SIMULATED wherever it stands in for real sensor/RF hardware.
"""

import time
import math
import random
import hashlib
import hmac
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import streamlit as st
import folium
from streamlit_folium import st_folium
import plotly.graph_objects as go

# ----------------------------------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Swarm Sentinel — Infrastructure Protection C2",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------
# SITE / SCENARIO CONSTANTS
# ----------------------------------------------------------------------------
# A fictional substation site (lat/lon center) — purely for map rendering.
SITE_CENTER = (37.7749, -122.4194)
SITE_RADIUS_DEG = 0.0065  # ~700m patrol radius

ASSET_TYPES = ["Substation Transformer", "Perimeter Fence Gate", "Control Building",
               "Water Intake Valve", "Communications Mast"]

TARGET_CLASSES = ["person", "vehicle", "tool-near-equipment", "unknown-object"]
TARGET_CLASS_RISK = {
    "person": 0.35,
    "vehicle": 0.45,
    "tool-near-equipment": 0.85,
    "unknown-object": 0.55,
}

DRONE_COLORS = ["#00E5FF", "#FF6B35", "#7CFC00", "#FFD23F", "#C77DFF"]

MAX_DRONES = 5
MIN_DRONES = 3


# ----------------------------------------------------------------------------
# DATA MODELS
# ----------------------------------------------------------------------------
@dataclass
class Drone:
    id: str
    color: str
    zone_index: int
    angle: float               # position along its patrol circle (radians)
    angular_speed: float       # radians per tick (before global speed multiplier)
    radius: float
    center: tuple
    alt_m: float
    battery_pct: float = 100.0
    # security state
    gps_true: tuple = (0.0, 0.0)
    gps_reported: tuple = (0.0, 0.0)
    ins_estimate: tuple = (0.0, 0.0)
    gps_spoofed: bool = False
    spoof_divergence_m: float = 0.0
    rf_rssi_dbm: float = -55.0
    rf_packet_loss_pct: float = 0.2
    jammed: bool = False
    rth_active: bool = False
    link_encrypted: bool = True
    mutual_auth_ok: bool = True
    session_key_fp: str = ""
    assigned_target_id: str = None
    status: str = "PATROL"  # PATROL, TRACKING, RTH, GROUNDED


@dataclass
class Target:
    id: str
    cls: str
    lat: float
    lon: float
    heading: float
    speed_deg: float
    risk: float
    first_seen: datetime
    last_seen: datetime
    tracked_by: str = None
    path: list = field(default_factory=list)


@dataclass
class ThreatEvent:
    ts: datetime
    severity: str  # INFO, WARNING, CRITICAL
    source: str
    message: str


# ----------------------------------------------------------------------------
# CRYPTO-STYLE MUTUAL AUTH HANDSHAKE (SIMULATED, but real hashing)
# ----------------------------------------------------------------------------
GCS_MASTER_SECRET = b"ground-station-master-secret-DO-NOT-USE-IN-PROD"

def derive_session_key(drone_id: str, nonce: str) -> str:
    """HMAC-SHA256 based session key derivation — stands in for the
    TLS/AES-256 mutual-auth handshake between drone and ground control."""
    mac = hmac.new(GCS_MASTER_SECRET, f"{drone_id}:{nonce}".encode(), hashlib.sha256)
    return mac.hexdigest()[:16]


# ----------------------------------------------------------------------------
# SIMULATION INITIALIZATION
# ----------------------------------------------------------------------------
def meters_to_deg_lat(m):
    return m / 111320.0

def meters_to_deg_lon(m, lat):
    return m / (111320.0 * math.cos(math.radians(lat)))

def haversine_m(p1, p2):
    lat1, lon1 = p1
    lat2, lon2 = p2
    R = 6371000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlmb / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def init_swarm(n_drones: int):
    drones = []
    for i in range(n_drones):
        zone_angle_offset = (2 * math.pi / n_drones) * i
        radius = SITE_RADIUS_DEG * random.uniform(0.55, 0.95)
        d = Drone(
            id=f"UAV-{i+1:02d}",
            color=DRONE_COLORS[i % len(DRONE_COLORS)],
            zone_index=i,
            angle=zone_angle_offset,
            angular_speed=random.uniform(0.018, 0.028) * random.choice([1, -1]),
            radius=radius,
            center=SITE_CENTER,
            alt_m=random.uniform(60, 110),
            battery_pct=random.uniform(78, 100),
        )
        nonce = hashlib.sha256(f"{d.id}-{time.time()}".encode()).hexdigest()[:8]
        d.session_key_fp = derive_session_key(d.id, nonce)
        lat = d.center[0] + d.radius * math.sin(d.angle)
        lon = d.center[1] + d.radius * math.cos(d.angle)
        d.gps_true = (lat, lon)
        d.gps_reported = (lat, lon)
        d.ins_estimate = (lat, lon)
        drones.append(d)
    return drones


def spawn_target():
    angle = random.uniform(0, 2 * math.pi)
    r = SITE_RADIUS_DEG * random.uniform(0.15, 1.05)
    lat = SITE_CENTER[0] + r * math.sin(angle)
    lon = SITE_CENTER[1] + r * math.cos(angle)
    cls = random.choices(TARGET_CLASSES, weights=[0.4, 0.3, 0.15, 0.15])[0]
    now = datetime.now()
    return Target(
        id=f"TGT-{random.randint(1000,9999)}",
        cls=cls,
        lat=lat, lon=lon,
        heading=random.uniform(0, 2 * math.pi),
        speed_deg=random.uniform(0.00002, 0.00006),
        risk=TARGET_CLASS_RISK[cls] * random.uniform(0.85, 1.15),
        first_seen=now,
        last_seen=now,
    )


def init_state():
    if "initialized" in st.session_state:
        return
    st.session_state.initialized = True
    st.session_state.tick = 0
    st.session_state.sim_speed = 1.0
    st.session_state.n_drones = 4
    st.session_state.drones = init_swarm(4)
    st.session_state.targets = {}
    st.session_state.threat_log = []
    st.session_state.track_history = []  # flattened rows for playback
    st.session_state.detections_log = []
    st.session_state.attack_mode = "None"
    st.session_state.auto_run = True
    st.session_state.last_tick_time = time.time()
    st.session_state.total_detections = 0
    st.session_state.spoof_alerts = 0
    st.session_state.jam_alerts = 0

    # seed a couple of initial targets so the demo is populated immediately
    for _ in range(3):
        t = spawn_target()
        st.session_state.targets[t.id] = t

    log_event("INFO", "SYSTEM", "Swarm initialized. 4 UAVs airborne, patrol pattern established.")
    log_event("INFO", "SYSTEM", "TLS 1.3 / AES-256-GCM tunnels established to all UAVs. Mutual-auth handshake OK.")


def log_event(sev, source, msg):
    st.session_state.threat_log.append(
        ThreatEvent(ts=datetime.now(), severity=sev, source=source, message=msg)
    )
    # cap log length
    if len(st.session_state.threat_log) > 400:
        st.session_state.threat_log = st.session_state.threat_log[-400:]


# ----------------------------------------------------------------------------
# SIMULATION STEP — this is what makes the map "live"
# ----------------------------------------------------------------------------
def step_simulation(dt_ticks: float):
    """Advance the whole simulation by dt_ticks (fractional ticks allowed).
    Called every Streamlit rerun based on wall-clock elapsed time * sim_speed.
    """
    drones = st.session_state.drones
    targets = st.session_state.targets
    attack_mode = st.session_state.attack_mode

    # ---- occasionally spawn / despawn targets ----
    if random.random() < 0.02 * dt_ticks and len(targets) < 7:
        t = spawn_target()
        targets[t.id] = t
        log_event("INFO", "DETECTION-NET", f"New contact acquired: {t.id} ({t.cls}) entering perimeter.")

    stale_ids = [tid for tid, t in targets.items()
                 if (datetime.now() - t.last_seen) > timedelta(seconds=40)]
    for tid in stale_ids:
        if random.random() < 0.15:
            del targets[tid]

    # ---- move targets ----
    for t in targets.values():
        t.heading += random.uniform(-0.15, 0.15) * dt_ticks
        t.lat += math.sin(t.heading) * t.speed_deg * dt_ticks
        t.lon += math.cos(t.heading) * t.speed_deg * dt_ticks
        # keep loosely within site bounds (soft bounce)
        d_from_center = haversine_m((t.lat, t.lon), SITE_CENTER)
        if d_from_center > SITE_RADIUS_DEG * 111320 * 1.15:
            t.heading += math.pi  # turn around

    # ---- move drones along patrol circles ----
    for d in drones:
        if d.status == "RTH":
            # spiral inward toward center (returning home) then re-launch
            d.radius = max(d.radius * 0.90, SITE_RADIUS_DEG * 0.05)
            d.angle += d.angular_speed * dt_ticks * 2
            if d.radius <= SITE_RADIUS_DEG * 0.07:
                d.status = "PATROL"
                d.radius = SITE_RADIUS_DEG * random.uniform(0.55, 0.95)
                d.jammed = False
                d.rth_active = False
                d.rf_rssi_dbm = -55.0
                d.rf_packet_loss_pct = 0.2
                log_event("INFO", d.id, "RTH complete. Link re-acquired, resuming patrol.")
        else:
            d.angle += d.angular_speed * dt_ticks

        lat = d.center[0] + d.radius * math.sin(d.angle)
        lon = d.center[1] + d.radius * math.cos(d.angle)
        d.gps_true = (lat, lon)
        d.ins_estimate = (
            lat + random.gauss(0, meters_to_deg_lat(0.4)),
            lon + random.gauss(0, meters_to_deg_lon(0.4, lat)),
        )

        # ---- GPS spoofing simulation ----
        if attack_mode == "GPS Spoofing" and d.id == st.session_state.get("attack_target_drone"):
            drift_m = min(3 + st.session_state.tick * 0.9, 220)
            d.gps_reported = (
                lat + meters_to_deg_lat(drift_m),
                lon + meters_to_deg_lon(drift_m * 0.6, lat),
            )
        else:
            d.gps_reported = (
                lat + random.gauss(0, meters_to_deg_lat(0.3)),
                lon + random.gauss(0, meters_to_deg_lon(0.3, lat)),
            )

        divergence = haversine_m(d.gps_reported, d.ins_estimate)
        d.spoof_divergence_m = divergence
        was_spoofed = d.gps_spoofed
        d.gps_spoofed = divergence > 25.0
        if d.gps_spoofed and not was_spoofed:
            st.session_state.spoof_alerts += 1
            log_event("CRITICAL", d.id,
                       f"GNSS/INS divergence {divergence:.1f} m exceeds 25 m threshold — "
                       f"GPS SPOOFING SUSPECTED. Falling back to visual-inertial odometry.")
        elif not d.gps_spoofed and was_spoofed:
            log_event("INFO", d.id, "GNSS/INS divergence back within nominal bounds.")

        # ---- RF jamming simulation ----
        if attack_mode == "RF Jamming" and d.id == st.session_state.get("attack_target_drone"):
            d.rf_rssi_dbm = max(-95, d.rf_rssi_dbm - 2.2 * dt_ticks)
            d.rf_packet_loss_pct = min(98, d.rf_packet_loss_pct + 4.0 * dt_ticks)
        else:
            d.rf_rssi_dbm = -55 + random.gauss(0, 1.5)
            d.rf_packet_loss_pct = max(0, min(3, d.rf_packet_loss_pct + random.gauss(0, 0.4)))

        was_jammed = d.jammed
        d.jammed = d.rf_packet_loss_pct > 35 or d.rf_rssi_dbm < -85
        if d.jammed and not was_jammed and d.status != "RTH":
            log_event("CRITICAL", d.id,
                       f"RF link degraded — RSSI {d.rf_rssi_dbm:.0f} dBm, packet loss "
                       f"{d.rf_packet_loss_pct:.0f}%. JAMMING SUSPECTED. Triggering autonomous RTH.")
            d.status = "RTH"
            d.rth_active = True
            st.session_state.jam_alerts += 1

        d.battery_pct = max(2, d.battery_pct - 0.015 * dt_ticks)

        # record track history (sparse sampling)
        if random.random() < 0.35:
            st.session_state.track_history.append({
                "ts": datetime.now(), "drone": d.id, "lat": lat, "lon": lon,
                "status": d.status,
            })

    if len(st.session_state.track_history) > 3000:
        st.session_state.track_history = st.session_state.track_history[-3000:]

    # ---- decentralized target assignment / hand-off ----
    assign_and_track(drones, targets)

    st.session_state.tick += dt_ticks


def assign_and_track(drones, targets):
    """Simple decentralized auction: each active (non-RTH) drone claims the
    nearest unclaimed-or-its-own target within its sensor radius. Hand-off
    occurs when a target drifts closer to a neighboring drone's zone."""
    SENSOR_RADIUS_M = 260

    active = [d for d in drones if d.status != "RTH"]
    # clear stale assignments
    for d in active:
        if d.assigned_target_id and d.assigned_target_id not in targets:
            d.assigned_target_id = None
            d.status = "PATROL"

    for t in targets.values():
        best_drone, best_dist = None, 1e9
        for d in active:
            dist = haversine_m(d.gps_true, (t.lat, t.lon))
            if dist < best_dist:
                best_dist = dist
                best_drone = d

        currently_tracking = t.tracked_by
        if best_drone and best_dist <= SENSOR_RADIUS_M:
            if currently_tracking != best_drone.id:
                # hand-off event
                if currently_tracking:
                    old = next((d for d in drones if d.id == currently_tracking), None)
                    if old:
                        old.assigned_target_id = None
                        if old.status == "TRACKING":
                            old.status = "PATROL"
                    log_event("INFO", "COORD-LAYER",
                               f"Hand-off: {t.id} transferred {currently_tracking} -> {best_drone.id} "
                               f"(decentralized zone auction).")
                else:
                    st.session_state.total_detections += 1
                    st.session_state.detections_log.append({
                        "ts": datetime.now(), "target": t.id, "class": t.cls,
                        "drone": best_drone.id, "risk": round(t.risk, 2),
                    })
                    sev = "WARNING" if t.risk < 0.7 else "CRITICAL"
                    log_event(sev, best_drone.id,
                               f"Onboard YOLOv8n inference: {t.cls} detected (conf "
                               f"{random.uniform(0.72,0.97):.2f}), risk score {t.risk:.2f}.")
                t.tracked_by = best_drone.id
                best_drone.assigned_target_id = t.id
                best_drone.status = "TRACKING"
            t.last_seen = datetime.now()
        else:
            if currently_tracking:
                old = next((d for d in drones if d.id == currently_tracking), None)
                if old:
                    old.assigned_target_id = None
                    old.status = "PATROL"
            t.tracked_by = None


# ----------------------------------------------------------------------------
# MAP RENDERING
# ----------------------------------------------------------------------------
def build_map(show_history=False):
    # NOTE: "CartoDB dark_matter" tiles are fetched from an external CDN.
    # Combined with a fast auto-rerun loop, the map iframe was being torn
    # down and rebuilt faster than those tiles could load, so the map
    # frequently appeared blank/unclear. Using the built-in OpenStreetMap
    # tile source (bundled with folium, no extra external dependency) plus
    # throttled rebuilds (see render loop below) fixes this.
    m = folium.Map(location=SITE_CENTER, zoom_start=16, tiles="OpenStreetMap")

    # protected assets
    random.seed(42)
    for i, name in enumerate(ASSET_TYPES):
        angle = (2 * math.pi / len(ASSET_TYPES)) * i
        r = SITE_RADIUS_DEG * 0.35
        lat = SITE_CENTER[0] + r * math.sin(angle)
        lon = SITE_CENTER[1] + r * math.cos(angle)
        folium.Marker(
            [lat, lon],
            tooltip=name,
            icon=folium.Icon(color="gray", icon="industry", prefix="fa"),
        ).add_to(m)
    random.seed()

    folium.Circle(SITE_CENTER, radius=SITE_RADIUS_DEG * 111320,
                  color="#3388ff", weight=1, fill=False, dash_array="5,5",
                  tooltip="Patrol perimeter").add_to(m)

    # historical tracks (playback)
    if show_history and st.session_state.track_history:
        by_drone = {}
        for row in st.session_state.track_history[-1500:]:
            by_drone.setdefault(row["drone"], []).append((row["lat"], row["lon"]))
        for d in st.session_state.drones:
            pts = by_drone.get(d.id, [])
            if len(pts) > 1:
                folium.PolyLine(pts, color=d.color, weight=2, opacity=0.5).add_to(m)

    # drones
    for d in st.session_state.drones:
        lat, lon = d.gps_true
        icon_color = "red" if d.status == "RTH" else ("orange" if d.gps_spoofed or d.jammed else "cadetblue")
        popup = (f"<b>{d.id}</b><br>Status: {d.status}<br>Alt: {d.alt_m:.0f} m<br>"
                 f"Battery: {d.battery_pct:.0f}%<br>RSSI: {d.rf_rssi_dbm:.0f} dBm<br>"
                 f"GNSS/INS Δ: {d.spoof_divergence_m:.1f} m")
        folium.Marker(
            [lat, lon], popup=popup, tooltip=f"{d.id} [{d.status}]",
            icon=folium.Icon(color=icon_color, icon="plane", prefix="fa"),
        ).add_to(m)
        folium.Circle([lat, lon], radius=260, color=d.color, weight=1,
                      fill=True, fill_opacity=0.04).add_to(m)
        if d.gps_spoofed:
            folium.PolyLine([d.gps_true, d.gps_reported], color="red", weight=2,
                            dash_array="3,6", tooltip="GNSS report vs. true/INS position").add_to(m)

    # targets
    for t in st.session_state.targets.values():
        color = "#39FF14" if t.risk < 0.5 else ("#FFD23F" if t.risk < 0.75 else "#FF073A")
        folium.CircleMarker(
            [t.lat, t.lon], radius=7, color=color, fill=True, fill_opacity=0.85,
            tooltip=f"{t.id} — {t.cls} (risk {t.risk:.2f})"
                    + (f" — tracked by {t.tracked_by}" if t.tracked_by else " — unassigned"),
        ).add_to(m)
        if t.tracked_by:
            d = next((dr for dr in st.session_state.drones if dr.id == t.tracked_by), None)
            if d:
                folium.PolyLine([d.gps_true, (t.lat, t.lon)], color=d.color,
                                weight=1.5, opacity=0.7).add_to(m)

    return m


# ----------------------------------------------------------------------------
# SIDEBAR
# ----------------------------------------------------------------------------
def sidebar_controls():
    st.sidebar.title("🛰️ Swarm Sentinel")
    st.sidebar.caption("Autonomous Multi-Drone Infrastructure Protection — C2 Dashboard")

    st.sidebar.subheader("Simulation")
    st.session_state.auto_run = st.sidebar.toggle("Live simulation running", value=st.session_state.auto_run)
    st.session_state.sim_speed = st.sidebar.slider(
        "Motion speed", min_value=0.25, max_value=3.0, value=st.session_state.sim_speed, step=0.25,
        help="Controls how fast drones/targets move across the map each refresh."
    )

    n = st.sidebar.slider("Swarm size", MIN_DRONES, MAX_DRONES, st.session_state.n_drones)
    if n != st.session_state.n_drones:
        st.session_state.n_drones = n
        st.session_state.drones = init_swarm(n)
        log_event("INFO", "SYSTEM", f"Swarm resized to {n} UAVs.")

    st.sidebar.subheader("🔴 Red-Team Injection")
    # NOTE: both selectboxes below are bound to session_state via `key=`.
    # Without a stable key, Streamlit's rapid auto-rerun loop (used for the
    # live map) can re-instantiate these widgets from their default index
    # on some reruns, causing the attack scenario to visually flicker back
    # to "None" every few frames. Binding to `key` makes Streamlit treat
    # the widget's value as persistent session state across reruns, so a
    # selection stays selected until the user changes it.
    attack = st.sidebar.selectbox(
        "Attack scenario", ["None", "GPS Spoofing", "RF Jamming"],
        key="attack_mode_widget",
    )

    drone_ids = [d.id for d in st.session_state.drones]
    if st.session_state.get("attack_target_drone") not in drone_ids:
        st.session_state.attack_target_drone = drone_ids[0] if drone_ids else None

    if attack != "None":
        target_drone = st.sidebar.selectbox(
            "Target UAV", drone_ids, key="attack_target_drone",
        )

    if attack != st.session_state.attack_mode:
        st.session_state.attack_mode = attack
        if attack == "None":
            log_event("INFO", "RED-TEAM", "Attack scenario cleared.")
        else:
            log_event("WARNING", "RED-TEAM", f"Injecting {attack} against selected UAV.")

    st.sidebar.subheader("Map layers")
    show_history = st.sidebar.checkbox("Show historical track playback", value=False)

    st.sidebar.divider()
    st.sidebar.caption("TLS 1.3 / AES-256-GCM · HMAC-SHA256 mutual-auth simulated per drone session.")
    return show_history


# ----------------------------------------------------------------------------
# THREAT MODEL / ARCHITECTURE REPORT (Requirement 7 + pipeline documentation)
# ----------------------------------------------------------------------------
def render_threat_model_report():
    st.markdown("""
## System Architecture

**Edge inference pipeline (per drone).** Each UAV runs YOLOv8-nano (or YOLO-World
for open-vocabulary "tool near equipment" classes) on a Jetson Orin Nano / Jetson
Nano, at 640×640 or 512×512 input resolution, quantized to FP16/INT8 via TensorRT.
Because targets are small and viewed obliquely from altitude, the pipeline adds:
tiled inference (4 overlapping crops re-stitched with NMS) to recover small-object
recall lost at low resolution; a person/vehicle/tool-class head fine-tuned on
oblique aerial data (e.g. VisDrone/UAVDT-style augmentation — synthetic rotation,
altitude-scale jitter, motion blur); and a lightweight tracker (ByteTrack) to
smooth per-frame detections into stable tracks before they're published to the
coordination layer. Target inference budget: 15–30 FPS at 15–25 W on Orin Nano.

**Swarm coordination.** Built on ROS 2 + PX4 SITL/Gazebo for simulation, or PX4
+ MAVSDK on real hardware. Each drone publishes detected-target state (position,
class, confidence, track ID) over a shared mesh (ROS 2 DDS or a lightweight
pub/sub over the encrypted link). Target ownership is resolved by a **decentralized
nearest-drone auction** — no central scheduler is required for hand-off, so the
swarm degrades gracefully if the ground station or any single drone is lost.

**GPS-spoofing detection.** Each drone continuously compares its reported GNSS
fix against an independent visual-inertial odometry / INS estimate. Divergence
beyond a calibrated threshold (~20–30 m, altitude-dependent) raises a CRITICAL
alert and switches the navigation source to VIO/INS until GNSS re-converges.

**RF-jamming detection.** Telemetry link RSSI and packet-loss are monitored on a
rolling window; sustained degradation (high loss + falling RSSI, not just a
single dropped packet) triggers autonomous return-to-home, independent of
ground-station confirmation — the drone must be able to protect itself even if
the C2 link is the thing being attacked.

**Link security.** Drone↔ground telemetry and video run over TLS 1.3 with
AES-256-GCM. A per-session key is derived via an HMAC-based mutual-authentication
handshake before either side accepts commands or video — this defeats naive
command-injection and video-hijacking attempts that don't hold the shared secret.

**Ground station.** Fuses all drones' detections into one geospatial map
(Folium/Leaflet), retains a track history buffer for playback, and surfaces
security-module state (spoof/jam/auth) per drone in real time.

---

## Threat Model
""")

    threat_data = [
        {
            "Vector": "🛩️ Physical — drone capture / tamper",
            "Description": "Adversary physically intercepts or captures a landed/downed UAV to extract keys, firmware, or captured imagery.",
            "Mitigations": "Per-session (not long-lived) key derivation so a captured key doesn't compromise the fleet; encrypted onboard storage; secure-boot/signed-firmware on Jetson where supported; geofenced auto-land away from perimeter breach points; tamper-evident enclosure.",
        },
        {
            "Vector": "🛰️ Physical/RF — GPS spoofing / meaconing",
            "Description": "False GNSS signals fed to the drone to induce navigation error, forced landing, or geofence bypass.",
            "Mitigations": "GNSS vs. VIO/INS cross-validation (this app's spoof module); automatic fallback to INS/visual nav on divergence; multi-constellation + RAIM where hardware supports it; alert propagated to ground station and swarm-wide.",
        },
        {
            "Vector": "📡 RF — telemetry/control-link jamming",
            "Description": "Broadband or protocol-targeted jamming of the C2/telemetry radio to sever control or blind the operator.",
            "Mitigations": "RSSI + packet-loss trend detection (this app's jam module); autonomous RTH fail-safe that does not require ground confirmation; frequency-hopping spread spectrum radios where available; pre-programmed loss-of-link behavior (hold, RTH, or land) as a hard fallback independent of software.",
        },
        {
            "Vector": "📡 RF — video downlink interception",
            "Description": "Passive eavesdropping on the analog/unencrypted video feed to surveil the surveillance operation itself.",
            "Mitigations": "Encrypted video downlink (TLS/AES-256-GCM) instead of analog FPV; periodic key rotation; disable/blackout of the feed if unauthenticated receivers are suspected.",
        },
        {
            "Vector": "💻 Cyber — command injection / spoofed ground station",
            "Description": "Attacker sends forged MAVLink/command traffic to hijack a drone or extract data by impersonating the ground station.",
            "Mitigations": "Mutual TLS-style authentication handshake before command acceptance (this app's auth module); command sequence numbers / replay protection; per-drone unique credentials so one compromised drone can't impersonate the ground station to others.",
        },
        {
            "Vector": "💻 Cyber — ground-station / dashboard compromise",
            "Description": "The fusion dashboard or its host is compromised, exposing the full common operating picture or issuing rogue commands.",
            "Mitigations": "Principle of least privilege between the dashboard (read-mostly) and the command path; network segmentation between the operator UI and the drone C2 network; audit logging of all operator actions (see Live Threat Feed).",
        },
        {
            "Vector": "💻 Cyber — ML model attacks (adversarial patches / data poisoning)",
            "Description": "Physical adversarial patterns or targeted retraining data designed to blind or mislead the onboard YOLO model.",
            "Mitigations": "Redundant cross-drone confirmation before high-risk classification is trusted; periodic model revalidation against a held-out clean set; anomaly flag when one drone's detections diverge sharply from neighboring drones covering the same zone.",
        },
        {
            "Vector": "🔋 Availability — battery/DoS exhaustion via forced maneuvering",
            "Description": "Repeated false-positive triggers or forced RTH cycles used to drain the swarm's endurance and create coverage gaps.",
            "Mitigations": "Rate-limiting on RTH re-trigger; staggered patrol rotation with reserve drones (swarm sized above minimum coverage requirement); battery-aware scheduling so degraded units hand off zones before critical thresholds.",
        },
    ]
    st.dataframe(pd.DataFrame(threat_data), use_container_width=True, hide_index=True,
                 column_config={"Description": st.column_config.TextColumn(width="medium"),
                                "Mitigations": st.column_config.TextColumn(width="large")})

    st.markdown("""
---
## Simulation Notes

This dashboard runs a **live, self-contained simulation** of the swarm's motion,
detections, and security events — driven by the same coordination/detection/
security logic described above, updated every refresh. It is designed to be
paired with:

- **PX4 SITL + Gazebo / ROS 2** for physics-accurate multi-drone flight simulation
  (this dashboard's coordination and hand-off logic maps directly onto ROS 2
  topics published by each SITL instance).
- **A real Jetson Nano/Orin Nano** running the YOLOv8n/YOLO-World pipeline
  on recorded or live oblique aerial footage for on-device inference validation.

Use the **Red-Team Injection** panel in the sidebar to trigger a live GPS-spoofing
or RF-jamming event against a chosen UAV and watch the detection + fail-safe
modules respond in real time.
""")


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
def main():
    init_state()
    show_history = sidebar_controls()

    # ---- advance simulation based on wall-clock time * speed ----
    now = time.time()
    elapsed = now - st.session_state.last_tick_time
    st.session_state.last_tick_time = now
    if st.session_state.auto_run:
        dt_ticks = max(0.2, min(elapsed, 1.0)) * st.session_state.sim_speed * 3.0
        step_simulation(dt_ticks)

    drones = st.session_state.drones
    targets = st.session_state.targets

    st.title("🛰️ Swarm Sentinel — Critical Infrastructure Protection")
    st.caption("Live autonomous swarm simulation · decentralized coordination · onboard edge inference · "
               "GPS-spoofing & RF-jamming resilience")

    # ---- top KPI row ----
    n_active = sum(1 for d in drones if d.status != "RTH")
    n_rth = sum(1 for d in drones if d.status == "RTH")
    n_spoofed = sum(1 for d in drones if d.gps_spoofed)
    n_jammed = sum(1 for d in drones if d.jammed)
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("UAVs Airborne", f"{n_active}/{len(drones)}", f"-{n_rth} RTH" if n_rth else None)
    k2.metric("Active Targets", len(targets))
    k3.metric("Total Detections", st.session_state.total_detections)
    k4.metric("GPS-Spoof Alerts", st.session_state.spoof_alerts,
              delta="ACTIVE" if n_spoofed else None, delta_color="inverse")
    k5.metric("Jamming Alerts", st.session_state.jam_alerts,
              delta="ACTIVE" if n_jammed else None, delta_color="inverse")
    k6.metric("Avg Battery", f"{np.mean([d.battery_pct for d in drones]):.0f}%")

    tab_map, tab_swarm, tab_sec, tab_det, tab_report = st.tabs(
        ["🗺️ Live Threat Map", "🚁 Swarm Status", "🔐 Security Modules",
         "🎯 Detections", "📄 Threat Model & Architecture"]
    )

    # ================= LIVE MAP =================
    with tab_map:
        col_map, col_feed = st.columns([2.3, 1])
        with col_map:
            # Throttle map rebuilds to ~1 per second. Rebuilding the Folium
            # map (and its embedded Leaflet iframe) on every 50ms simulation
            # tick gave the map no time to actually paint in the browser,
            # which is what made it look blank/unclear. The rest of the
            # dashboard (KPIs, feed, tables) still updates every tick.
            last_map_build = st.session_state.get("last_map_build_time", 0)
            if (now - last_map_build) > 1.0 or "cached_map" not in st.session_state:
                st.session_state.cached_map = build_map(show_history=show_history)
                st.session_state.last_map_build_time = now
            st_folium(st.session_state.cached_map, width=None, height=560,
                      returned_objects=[], key="mainmap")
            st.caption("🟩 low risk · 🟨 medium risk · 🟥 high risk target · "
                       "🟠 drone icon = active security alert on that UAV · red dashed line = GNSS spoof offset")
        with col_feed:
            st.markdown("**Live Threat Feed**")
            feed_box = st.container(height=520)
            with feed_box:
                for ev in reversed(st.session_state.threat_log[-40:]):
                    icon = {"INFO": "🔵", "WARNING": "🟡", "CRITICAL": "🔴"}[ev.severity]
                    st.markdown(f"{icon} `{ev.ts.strftime('%H:%M:%S')}` **{ev.source}** — {ev.message}")

    # ================= SWARM STATUS =================
    with tab_swarm:
        rows = []
        for d in drones:
            rows.append({
                "UAV": d.id, "Status": d.status,
                "Altitude (m)": round(d.alt_m, 1),
                "Battery %": round(d.battery_pct, 1),
                "Assigned Target": d.assigned_target_id or "—",
                "RSSI (dBm)": round(d.rf_rssi_dbm, 1),
                "Packet Loss %": round(d.rf_packet_loss_pct, 1),
                "GNSS/INS Δ (m)": round(d.spoof_divergence_m, 1),
                "GPS Spoof": "⚠️ SUSPECTED" if d.gps_spoofed else "OK",
                "Link Auth": "✅" if d.mutual_auth_ok else "❌",
                "Session Key": d.session_key_fp,
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        st.markdown("##### Battery / Link Quality")
        fig = go.Figure()
        for d in drones:
            fig.add_trace(go.Bar(x=[d.id], y=[d.battery_pct], name=d.id,
                                  marker_color=d.color, showlegend=False))
        fig.update_layout(height=280, yaxis_title="Battery %", margin=dict(t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)

    # ================= SECURITY MODULES =================
    with tab_sec:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("### 🛰️ GPS-Spoofing Detection")
            st.caption("Cross-validates GNSS position reports against visual-odometry / INS estimates. "
                       "Alert threshold: 25 m divergence.")
            spoof_rows = [{"UAV": d.id, "Divergence (m)": round(d.spoof_divergence_m, 1),
                           "State": "🔴 SPOOF SUSPECTED" if d.gps_spoofed else "🟢 Nominal"}
                          for d in drones]
            st.dataframe(pd.DataFrame(spoof_rows), use_container_width=True, hide_index=True)
            fig1 = go.Figure()
            for d in drones:
                fig1.add_trace(go.Bar(x=[d.id], y=[d.spoof_divergence_m],
                                       marker_color="#FF073A" if d.gps_spoofed else "#39FF14",
                                       showlegend=False))
            fig1.add_hline(y=25, line_dash="dash", line_color="orange", annotation_text="alert threshold")
            fig1.update_layout(height=260, yaxis_title="GNSS/INS divergence (m)", margin=dict(t=10, b=10))
            st.plotly_chart(fig1, use_container_width=True)

        with c2:
            st.markdown("### 📡 RF-Link Jamming Detection")
            st.caption("Monitors RSSI + packet-loss trend. Triggers autonomous RTH fail-safe on sustained degradation.")
            jam_rows = [{"UAV": d.id, "RSSI (dBm)": round(d.rf_rssi_dbm, 1),
                         "Packet Loss %": round(d.rf_packet_loss_pct, 1),
                         "State": "🔴 JAMMED → RTH" if d.jammed else "🟢 Nominal"}
                        for d in drones]
            st.dataframe(pd.DataFrame(jam_rows), use_container_width=True, hide_index=True)
            fig2 = go.Figure()
            for d in drones:
                fig2.add_trace(go.Bar(x=[d.id], y=[d.rf_packet_loss_pct],
                                       marker_color="#FF073A" if d.jammed else "#39FF14",
                                       showlegend=False))
            fig2.add_hline(y=35, line_dash="dash", line_color="orange", annotation_text="jam threshold")
            fig2.update_layout(height=260, yaxis_title="Packet loss %", margin=dict(t=10, b=10))
            st.plotly_chart(fig2, use_container_width=True)

        st.divider()
        st.markdown("### 🔐 Encrypted C2 / Mutual Authentication")
        auth_rows = [{"UAV": d.id, "Transport": "TLS 1.3 + AES-256-GCM",
                      "Mutual Auth": "✅ Verified" if d.mutual_auth_ok else "❌ FAILED",
                      "Session Key (HMAC-SHA256 fp)": d.session_key_fp} for d in drones]
        st.dataframe(pd.DataFrame(auth_rows), use_container_width=True, hide_index=True)
        st.caption("Session keys are derived per-drone via HMAC-SHA256(master_secret, drone_id‖nonce) "
                   "at link establishment, simulating the mutual-auth handshake that precedes the TLS "
                   "video/telemetry tunnel. A failed handshake blocks command acceptance at the drone.")

    # ================= DETECTIONS =================
    with tab_det:
        st.markdown("### Fused Detections (all UAVs)")
        if st.session_state.detections_log:
            df = pd.DataFrame(st.session_state.detections_log[-200:]).sort_values("ts", ascending=False)
            st.dataframe(df, use_container_width=True, hide_index=True, height=420)
        else:
            st.info("No detections logged yet — the swarm is patrolling and will report contacts as they enter sensor range.")

        st.markdown("### Current Target Board")
        cur_rows = [{"Target": t.id, "Class": t.cls, "Risk": round(t.risk, 2),
                     "Tracked By": t.tracked_by or "unassigned",
                     "First Seen": t.first_seen.strftime("%H:%M:%S"),
                     "Last Seen": t.last_seen.strftime("%H:%M:%S")}
                    for t in targets.values()]
        st.dataframe(pd.DataFrame(cur_rows), use_container_width=True, hide_index=True)

    # ================= THREAT MODEL REPORT =================
    with tab_report:
        render_threat_model_report()

    # ---- auto-refresh loop ----
    if st.session_state.auto_run:
        time.sleep(0.05)
        st.rerun()


if __name__ == "__main__":
    main()