// Natural text editing in the active text box: a hidden textarea owns the text, selection, IME, paste and undo; this
// file draws the caret and selection over the render and maps pointer / vertical-arrow input through the box layout.
import { findIndexOnLineAt, hitTestLayout, measureCaretPosition } from "./layout.js";
/** Wires a textarea and overlay so typing edits the active text; `onTextChange` fires on every edit. */
export function attachSurfaceEditor(surface, hooks) {
    const { onTextChange, onSelectionChange, getLayout } = hooks;
    const input = document.createElement("textarea");
    input.className = "hidden-input";
    input.spellcheck = false;
    input.autocapitalize = "off";
    input.setAttribute("autocomplete", "off");
    input.setAttribute("aria-label", "Text");
    surface.append(input);
    const selectionLayer = document.createElement("div");
    selectionLayer.className = "selection";
    const caret = document.createElement("div");
    caret.className = "caret";
    surface.append(selectionLayer, caret);
    input.addEventListener("input", onTextChange);
    document.addEventListener("selectionchange", onSelectionChange);
    input.addEventListener("keyup", onSelectionChange);
    // Up / down follow our centred, wrapped lines, not the hidden textarea's.
    let goalX = null;
    input.addEventListener("keydown", (e) => {
        const layout = getLayout();
        if (!layout || (e.key !== "ArrowUp" && e.key !== "ArrowDown") || e.metaKey || e.ctrlKey || e.altKey) {
            goalX = null;
            return;
        }
        e.preventDefault();
        const focus = input.selectionDirection === "backward" ? input.selectionStart : input.selectionEnd;
        const pos = measureCaretPosition(layout, focus);
        goalX ??= pos.x;
        const line = pos.line + (e.key === "ArrowUp" ? -1 : 1);
        const target = line < 0 ? 0 : line >= layout.lines.length ? input.value.length : findIndexOnLineAt(layout, line, goalX);
        if (e.shiftKey) {
            const anchor = input.selectionDirection === "backward" ? input.selectionEnd : input.selectionStart;
            input.setSelectionRange(Math.min(anchor, target), Math.max(anchor, target), target < anchor ? "backward" : "forward");
        }
        else
            input.setSelectionRange(target, target);
        onSelectionChange();
    });
    // Click places the caret; drag moves the box (Alt + drag or Shift + drag selects text instead).
    let dragAnchor = null;
    let drag = null;
    const indexAt = (e) => { const l = getLayout(); return l ? hitTestLayout(l, e.clientX, e.clientY) : input.value.length; };
    surface.addEventListener("pointerdown", (e) => {
        e.preventDefault();
        if (!hooks.claimPointerDown(e) || !getLayout())
            return;
        input.focus();
        const i = indexAt(e);
        dragAnchor = e.shiftKey ? input.selectionStart : i;
        drag = { x: e.clientX, y: e.clientY, selecting: e.altKey || e.shiftKey, moving: false };
        input.setSelectionRange(Math.min(dragAnchor, i), Math.max(dragAnchor, i), i < dragAnchor ? "backward" : "forward");
        surface.setPointerCapture(e.pointerId);
        onSelectionChange();
    });
    surface.addEventListener("pointermove", (e) => {
        if (dragAnchor === null || !drag)
            return;
        const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
        if (!drag.selecting) {
            drag.moving ||= Math.hypot(dx, dy) > 4;
            if (drag.moving)
                hooks.onBoxDrag(dx, dy, false);
            return;
        }
        const i = indexAt(e);
        input.setSelectionRange(Math.min(dragAnchor, i), Math.max(dragAnchor, i), i < dragAnchor ? "backward" : "forward");
        onSelectionChange();
    });
    // A drag ends on release, cancel or lost capture; without the last two, the grabbing cursor could stay forever.
    const endBoxDrag = (e) => {
        if (drag?.moving)
            hooks.onBoxDrag(e.clientX - drag.x, e.clientY - drag.y, true);
        dragAnchor = null;
        drag = null;
    };
    surface.addEventListener("pointerup", endBoxDrag);
    surface.addEventListener("pointercancel", endBoxDrag);
    surface.addEventListener("lostpointercapture", endBoxDrag);
    // Double click selects a word.
    surface.addEventListener("dblclick", () => {
        if (!getLayout())
            return;
        const text = input.value, isWord = (c) => !!c && /[\p{L}\p{N}_'’-]/u.test(c);
        let a = input.selectionStart, b = a;
        while (a > 0 && isWord(text[a - 1]))
            a--;
        while (b < text.length && isWord(text[b]))
            b++;
        input.setSelectionRange(a, b);
        onSelectionChange();
    });
    window.addEventListener("focus", () => { if (getLayout())
        input.focus(); });
    function replaceEditedText(text) {
        input.value = text;
        input.focus();
        input.setSelectionRange(text.length, text.length);
    }
    function showCaretAndSelection(layout, caretColor) {
        if (!layout) {
            caret.style.display = "none";
            selectionLayer.replaceChildren();
            return;
        }
        const { selectionStart: a, selectionEnd: b } = input;
        const focused = document.activeElement === input;
        const caretAt = measureCaretPosition(layout, input.selectionDirection === "backward" ? a : b);
        const top = caretAt.baseline - layout.capPx * 1.12;
        Object.assign(caret.style, { left: `${caretAt.x - 1}px`, top: `${top}px`, height: `${layout.capPx * 1.3}px`, background: caretColor, display: a === b && focused ? "block" : "none" });
        // Restart the blink so the caret is visible right after each move.
        caret.classList.remove("blink");
        void caret.offsetWidth;
        caret.classList.add("blink");
        input.style.left = `${caretAt.x}px`;
        input.style.top = `${top}px`;
        const rects = [];
        if (a !== b) {
            const first = measureCaretPosition(layout, a), last = measureCaretPosition(layout, b);
            for (let line = first.line; line <= last.line; line++) {
                const l = layout.lines[line];
                const x0 = line === first.line ? first.x : l.x;
                const x1 = line === last.line ? last.x : l.x + layout.measure(l.text);
                const r = document.createElement("div");
                Object.assign(r.style, { left: `${x0}px`, top: `${l.baseline - layout.capPx * 1.12}px`, width: `${Math.max(4, x1 - x0)}px`, height: `${layout.capPx * 1.3}px` });
                rects.push(r);
            }
        }
        selectionLayer.replaceChildren(...rects);
    }
    return { input, showCaretAndSelection, replaceEditedText };
}
