import { Vector3, MathUtils } from "three";

// Inspectable landmarks: the wind pass and blue ice in the near 3D field, the main summit in the photo range.
export function landmarks(sites) {
  const host = document.querySelector("#pins"),
    detail = document.querySelector("#detail");
  const projected = new Vector3();
  const pins = sites.map((site) => {
    const b = document.createElement("button");
    b.className = "pin";
    b.textContent = site.title;
    b.hidden = true;
    b.onclick = () => open(site);
    host.append(b);
    return b;
  });
  let selected = null,
    blend = 0,
    lastKey = "",
    camera,
    yaw = 0,
    pitch = 0,
    zoom = 0;
  function close() {
    if (selected) {
      detail.hidden = true;
      selected = null;
      lastKey = "";
    }
  }
  function open(site) {
    selected = site;
    // Freeze a relative correction. On release, ease this offset out even
    // if the viewer scrubs past the world anchor or restarts the flight.
    const delta = site.anchor.clone().sub(camera.position);
    zoom = site.far ? 0.45 : 0.3;
    yaw = Math.atan2(delta.x, -delta.z) - camera.userData.baseYaw;
    pitch =
      Math.atan2(delta.y, Math.hypot(delta.x, delta.z)) - camera.rotation.x;
    pins.forEach((b) => (b.hidden = true));
    detail.querySelector("strong").textContent = site.title;
    detail.querySelector("p").textContent = site.note;
    detail.hidden = false;
    detail.querySelector("button").focus({ preventScroll: true });
  }
  detail.querySelector("button").onclick = close;
  return {
    close,
    get active() {
      return !!selected;
    },
    hideSummit() {
      if (selected?.far) close();
    },
    focus(dt, reduced) {
      const goal = Number(!!selected);
      blend = reduced ? goal : MathUtils.damp(blend, goal, 7, dt);
      if (Math.abs(goal - blend) < 0.001) blend = goal;
      return {
        yaw: yaw * blend,
        pitch: pitch * blend,
        zoom: zoom * blend,
        blend,
      };
    },
    update(cam, p, enabled, weather) {
      camera = cam;
      const key = [
        p,
        cam.aspect,
        cam.quaternion.toArray().join(),
        enabled,
        blend,
        weather,
      ].join("|");
      if (key === lastKey) return;
      lastKey = key;
      sites.forEach((site, i) => {
        const b = pins[i];
        b.hidden = true;
        if (!enabled || blend > 0 || selected) return;
        if (p < site.range[0] || p > site.range[1]) return;
        if (site.far && weather === "snow") return;
        projected.copy(site.anchor).project(cam);
        if (
          Math.abs(projected.x) > 0.8 ||
          Math.abs(projected.y) > 0.72 ||
          projected.z > 1
        )
          return;
        b.style.left = (projected.x + 1) * 50 + "%";
        b.style.top = (1 - projected.y) * 50 + "%";
        b.hidden = false;
      });
    },
  };
}
