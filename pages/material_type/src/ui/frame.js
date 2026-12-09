export function mountSelectionFrame(host, hooks) {
    const frame = document.createElement("div");
    frame.className = "frame";
    for (const side of ["top", "right", "bottom", "left"]) {
        const edge = document.createElement("div");
        edge.className = `frame-edge ${side}`;
        frame.append(edge);
    }
    for (const corner of ["nw", "ne", "se", "sw"]) {
        const handle = document.createElement("div");
        handle.className = `frame-handle ${corner}`;
        frame.append(handle);
    }
    host.append(frame);
    let rect = null;
    function placeFrame(r, dx = 0, dy = 0, scale = 1) {
        const cx = (r.x0 + r.x1) / 2 + dx, cy = (r.y0 + r.y1) / 2 + dy;
        const w = (r.x1 - r.x0) * scale, h = (r.y1 - r.y0) * scale;
        Object.assign(frame.style, { display: "block", left: `${cx - w / 2}px`, top: `${cy - h / 2}px`, width: `${w}px`, height: `${h}px` });
    }
    frame.addEventListener("pointerdown", (e) => {
        const target = e.target;
        if (!rect || !(target.classList.contains("frame-edge") || target.classList.contains("frame-handle")))
            return;
        e.preventDefault();
        e.stopPropagation();
        const start = rect, sx = e.clientX, sy = e.clientY;
        const cx = (start.x0 + start.x1) / 2, cy = (start.y0 + start.y1) / 2;
        const scaling = target.classList.contains("frame-handle");
        const startDist = Math.max(8, Math.hypot(sx - cx, sy - cy));
        let dx = 0, dy = 0, factor = 1;
        target.setPointerCapture(e.pointerId);
        frame.classList.add("dragging");
        document.body.classList.add(scaling ? "scaling" : "dragging");
        const move = (m) => {
            if (scaling)
                factor = Math.max(0.15, Math.hypot(m.clientX - cx, m.clientY - cy) / startDist);
            else {
                dx = m.clientX - sx;
                dy = m.clientY - sy;
            }
            placeFrame(start, dx, dy, factor);
        };
        // Ends once, whichever comes first: release, cancel, or a lost capture (e.g. the frame hid mid-gesture, which
        // fires no pointerup and used to leave the body's resize cursor stuck).
        let ended = false;
        const up = () => {
            if (ended)
                return;
            ended = true;
            target.removeEventListener("pointermove", move);
            target.removeEventListener("lostpointercapture", up);
            removeEventListener("pointerup", up, true);
            removeEventListener("pointercancel", up, true);
            removeEventListener("blur", up);
            frame.classList.remove("dragging");
            document.body.classList.remove("dragging", "scaling");
            if (scaling && Math.abs(factor - 1) > 0.01)
                hooks.onScaleEnd(factor);
            else if (!scaling && Math.hypot(dx, dy) > 1)
                hooks.onMoveEnd(dx, dy);
        };
        target.addEventListener("pointermove", move);
        target.addEventListener("lostpointercapture", up);
        addEventListener("pointerup", up, true);
        addEventListener("pointercancel", up, true);
        addEventListener("blur", up);
    });
    function showFrameAround(r) {
        rect = r;
        if (!r)
            frame.style.display = "none";
        else if (!frame.classList.contains("dragging"))
            placeFrame(r);
    }
    return { showFrameAround, previewFrameMove: (dx, dy) => { if (rect)
            placeFrame(rect, dx, dy); } };
}
