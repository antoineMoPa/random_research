// The right rail (mockup option A): four buttons, each opening a small popover beside it.
//   T+  new text box in a free spot              Aa  font and size
//   ●   material (grouped Solid / Light / Signs), letters, colour, backlight (and wood cut)          ▭   back plate: none or plate (cutout / rectangle), colour, offset
//   ◐   background colour (dark, light, white, custom)
//   ↓   export a PNG (transparent background by default)
import { BACKDROP_COLORS, CONTOUR_LABELS, PLATE_OFFSET_RANGE_MM, LAYER_PROFILES, listContourColors, listContourKinds, MATERIAL_COLORS, MATERIAL_GROUPS, MATERIAL_PANEL_RULES, TILE_COLORS } from "../materials.js";
import { changeBoxMaterial, fitContourToMaterial, FONTS, WOOD_CUTS } from "../scene.js";
function buildElement(tag, className, text) {
    const el = document.createElement(tag);
    el.className = className;
    if (text)
        el.textContent = text;
    return el;
}
/** Buttons keep the caret in the text: they never take focus. */
function keepFocusOnText(el) {
    el.addEventListener("pointerdown", (e) => e.preventDefault());
}
/** A segmented control whose options can change (contour kinds and widths depend on the material). */
function buildSegment(onPick) {
    const el = buildElement("div", "segment");
    let shown = "";
    function showOptions(options, current) {
        const key = options.map((o) => o.label).join("|");
        if (key !== shown) {
            shown = key;
            el.replaceChildren(...options.map((o) => {
                const b = buildElement("button", "", o.label);
                b.dataset.value = String(o.value);
                keepFocusOnText(b);
                b.addEventListener("click", () => onPick(o.value));
                return b;
            }));
        }
        for (const b of el.children)
            b.classList.toggle("on", b.dataset.value === String(current));
    }
    return { el, showOptions };
}
/** Colour dots plus a custom colour picker at the end. */
function buildColorDots(onPick) {
    const el = buildElement("div", "dots");
    const custom = buildElement("input", "dot custom");
    custom.type = "color";
    custom.title = "Custom colour";
    custom.addEventListener("input", () => onPick(custom.value));
    function showColors(swatches, current) {
        const dots = swatches.map((s) => {
            const d = buildElement("button", "dot");
            d.style.background = s.color;
            d.title = s.label;
            d.classList.toggle("on", s.color.toLowerCase() === current.toLowerCase());
            keepFocusOnText(d);
            d.addEventListener("click", () => onPick(s.color));
            return d;
        });
        custom.value = current;
        custom.classList.toggle("on", !swatches.some((s) => s.color.toLowerCase() === current.toLowerCase()));
        el.replaceChildren(...dots, custom);
    }
    return { el, showColors };
}
export function mountRail(host, hooks) {
    const rail = buildElement("nav", "rail");
    const addButton = buildElement("button", "rail-button add", "T+");
    addButton.title = "New text box";
    const textButton = buildElement("button", "rail-button", "Aa");
    textButton.title = "Font and size";
    const materialButton = buildElement("button", "rail-button");
    materialButton.title = "Material";
    const materialDot = buildElement("span", "material-dot");
    materialButton.append(materialDot);
    const contourButton = buildElement("button", "rail-button");
    contourButton.title = "Back plate";
    const contourRing = buildElement("span", "contour-ring");
    contourButton.append(contourRing);
    const backdropButton = buildElement("button", "rail-button backdrop");
    backdropButton.title = "Background";
    const backdropDot = buildElement("span", "backdrop-dot");
    backdropButton.append(backdropDot);
    const exportButton = buildElement("button", "rail-button export");
    exportButton.title = "Export PNG";
    exportButton.innerHTML = '<svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M8 2.5v8M4.5 7 8 10.5 11.5 7M3 13.5h10"/></svg>';
    rail.append(addButton, buildElement("div", "rail-sep"), textButton, materialButton, contourButton, buildElement("div", "rail-sep"), backdropButton, exportButton);
    [addButton, textButton, materialButton, contourButton, backdropButton, exportButton].forEach(keepFocusOnText);
    const popover = buildElement("div", "popover");
    host.append(rail, popover);
    let open = null;
    let box = null;
    // ----- Text: font and size -----
    const textPanel = buildElement("div", "panel");
    const fontGrid = buildElement("div", "font-grid");
    const fontButtons = FONTS.map((f) => {
        const b = buildElement("button", "font", f.label);
        b.style.fontFamily = `"${f.family}"`;
        b.style.fontWeight = String(f.weight);
        keepFocusOnText(b);
        b.addEventListener("click", () => hooks.onBoxChange((x) => { x.fontId = f.id; }));
        fontGrid.append(b);
        return b;
    });
    const sizeRow = buildElement("div", "size-row");
    const size = buildElement("input", "size");
    Object.assign(size, { type: "range", min: "15", max: "160", step: "1" });
    const sizeValue = buildElement("span", "size-value");
    size.addEventListener("input", () => {
        sizeValue.textContent = `${size.value} mm`;
        hooks.onBoxChange((x) => { x.sizeMm = Number(size.value); });
    });
    sizeRow.append(size, sizeValue);
    // A material with its own font (MATERIAL_PANEL_RULES.lockedFontNote) greys the grid out and says why.
    const fontNote = buildElement("div", "font-note");
    textPanel.append(buildElement("div", "label", "Font"), fontGrid, fontNote, buildElement("div", "label", "Letter height"), sizeRow);
    // ----- Material: tiles rendered by the shader, one labelled grid per group (Solid, Light, Signs) -----
    const materialPanel = buildElement("div", "panel");
    const tileGroups = buildElement("div", "tile-groups");
    const tileButtons = new Map();
    for (const group of MATERIAL_GROUPS) {
        const tiles = buildElement("div", "tiles");
        for (const kind of group.kinds) {
            const b = buildElement("button", "tile");
            b.dataset.kind = kind;
            const swatch = buildElement("span", "swatch");
            b.append(swatch, buildElement("span", "tile-label", LAYER_PROFILES[kind].label));
            keepFocusOnText(b);
            b.addEventListener("click", () => hooks.onBoxChange((x) => changeBoxMaterial(x, kind)));
            tiles.append(b);
            tileButtons.set(kind, b);
        }
        tileGroups.append(buildElement("div", "group-label", group.label), tiles);
    }
    const materialColors = buildColorDots((color) => hooks.onBoxChange((x) => { x.color = color; }));
    const woodCut = buildSegment((cut) => hooks.onBoxChange((x) => { x.woodCut = cut; }));
    const woodCutLabel = buildElement("div", "label", "Cut");
    const letterMode = buildSegment((mode) => hooks.onBoxChange((x) => { x.reversed = mode === "reversed"; }));
    const lettersLabel = buildElement("div", "label", "Letters");
    const backlight = buildSegment((mode) => hooks.onBoxChange((x) => { x.backlight = mode === "on"; }));
    const backlightLabel = buildElement("div", "label", "Backlight");
    materialPanel.append(buildElement("div", "label", "Material"), tileGroups, lettersLabel, letterMode.el, buildElement("div", "label", "Colour"), materialColors.el, backlightLabel, backlight.el, woodCutLabel, woodCut.el);
    // ----- Contour -----
    const contourPanel = buildElement("div", "panel");
    const contourKind = buildSegment((kind) => hooks.onBoxChange((x) => { x.contour.kind = kind; fitContourToMaterial(x); }));
    const contourColors = buildColorDots((color) => hooks.onBoxChange((x) => { x.contour.color = color; }));
    const plateShape = buildSegment((shape) => hooks.onBoxChange((x) => { x.contour.plateShape = shape; }));
    const offsetRow = buildElement("div", "size-row");
    const offset = buildElement("input", "size");
    Object.assign(offset, { type: "range", min: String(PLATE_OFFSET_RANGE_MM[0]), max: String(PLATE_OFFSET_RANGE_MM[1]), step: "0.5" });
    const offsetValue = buildElement("span", "size-value");
    offset.addEventListener("input", () => {
        offsetValue.textContent = `${offset.value} mm`;
        hooks.onBoxChange((x) => { x.contour.widthMm = Number(offset.value); });
    });
    offsetRow.append(offset, offsetValue);
    const shapeLabel = buildElement("div", "label", "Shape"), offsetLabel = buildElement("div", "label", "Offset");
    contourPanel.append(buildElement("div", "label", "Back plate"), contourKind.el, shapeLabel, plateShape.el, buildElement("div", "label", "Colour"), contourColors.el, offsetLabel, offsetRow);
    // ----- Background -----
    const backdropPanel = buildElement("div", "panel");
    const backdropColors = buildColorDots((color) => { hooks.onBackdropChange(color); showBackdrop(); });
    backdropPanel.append(buildElement("div", "label", "Background"), backdropColors.el);
    function showBackdrop() {
        const color = hooks.getBackdropColor();
        backdropDot.style.background = color;
        backdropColors.showColors(BACKDROP_COLORS, color);
    }
    showBackdrop();
    // ----- Export -----
    const exportPanel = buildElement("div", "panel");
    const transparentRow = buildElement("label", "check-row");
    const transparent = buildElement("input", "");
    transparent.type = "checkbox";
    transparent.checked = true;
    transparentRow.append(transparent, document.createTextNode("Transparent background"));
    const exportGo = buildElement("button", "primary", "Export PNG");
    keepFocusOnText(exportGo);
    exportGo.addEventListener("click", () => { hooks.onExport(transparent.checked); openPopover(null); });
    exportPanel.append(buildElement("div", "label", "Export"), transparentRow, exportGo);
    const panels = {
        text: { panel: textPanel, button: textButton },
        material: { panel: materialPanel, button: materialButton },
        contour: { panel: contourPanel, button: contourButton },
        backdrop: { panel: backdropPanel, button: backdropButton },
        export: { panel: exportPanel, button: exportButton },
    };
    function openPopover(id) {
        open = id;
        for (const [key, p] of Object.entries(panels))
            p.button.classList.toggle("on", key === id);
        if (!id) {
            popover.classList.remove("open");
            return;
        }
        if (id === "material")
            paintTiles();
        popover.replaceChildren(panels[id].panel);
        popover.classList.add("open");
        const b = panels[id].button.getBoundingClientRect();
        const height = popover.offsetHeight;
        popover.style.top = `${Math.max(12, Math.min(innerHeight - height - 12, b.top + b.height / 2 - height / 2))}px`;
    }
    /** Tiles are rendered on first open (a few ms each), then cached. */
    function paintTiles() {
        tileButtons.forEach((b, kind) => {
            const swatch = b.firstElementChild;
            if (!swatch.style.backgroundImage)
                swatch.style.backgroundImage = `url(${hooks.renderSwatch(kind, TILE_COLORS[kind])})`;
        });
    }
    for (const [id, p] of Object.entries(panels)) {
        p.button.addEventListener("click", () => { if (box || id === "export" || id === "backdrop")
            openPopover(open === id ? null : id); });
    }
    addButton.addEventListener("click", () => { openPopover(null); hooks.onAddBox(); });
    addEventListener("keydown", (e) => { if (e.key === "Escape")
        openPopover(null); });
    function showBoxSettings(next) {
        box = next;
        rail.classList.toggle("idle", !box);
        if (!box) {
            openPopover(null);
            return;
        }
        materialDot.style.backgroundImage = `url(${hooks.renderSwatch(box.material, box.color)})`;
        const kinds = listContourKinds(box.material), rules = MATERIAL_PANEL_RULES[box.material];
        // Brick is just brick, and a reversed box is already a slab: no contour to choose.
        contourButton.hidden = kinds.length < 2 || !!box.reversed;
        letterMode.showOptions([{ value: "raised", label: "Raised" }, { value: "reversed", label: "Cut out" }], box.reversed ? "reversed" : "raised");
        if (contourButton.hidden && open === "contour")
            openPopover(null);
        contourRing.style.borderColor = box.contour.kind === "none" ? "rgba(255,255,255,0.35)" : box.contour.color;
        contourRing.classList.toggle("none", box.contour.kind === "none");
        fontButtons.forEach((b, i) => b.classList.toggle("on", FONTS[i].id === box.fontId));
        fontGrid.classList.toggle("disabled", !!rules.lockedFontNote);
        fontNote.textContent = rules.lockedFontNote ?? "";
        fontNote.hidden = !rules.lockedFontNote;
        if (document.activeElement !== size)
            size.value = String(box.sizeMm);
        sizeValue.textContent = `${box.sizeMm} mm`;
        tileButtons.forEach((b, kind) => b.classList.toggle("on", kind === box.material));
        lettersLabel.hidden = letterMode.el.hidden = !rules.letters;
        backlight.showOptions([{ value: "off", label: "Off" }, { value: "on", label: "On" }], box.backlight ? "on" : "off");
        // A reversed box lights as a light box: a diffuser behind the slab glows through the letter holes.
        backlightLabel.hidden = backlight.el.hidden = !rules.backlight;
        materialColors.showColors(MATERIAL_COLORS[box.material], box.color);
        woodCut.showOptions(WOOD_CUTS.map((c) => ({ value: c, label: c[0].toUpperCase() + c.slice(1) })), box.woodCut ?? "cathedral");
        woodCutLabel.hidden = woodCut.el.hidden = !rules.woodCut;
        contourKind.showOptions(kinds.map((k) => ({ value: k, label: CONTOUR_LABELS[k] })), box.contour.kind);
        contourColors.showColors(listContourColors(box.material), box.contour.color);
        const plate = box.contour.kind === "plate";
        plateShape.showOptions([{ value: "cutout", label: "Cutout" }, { value: "rectangle", label: "Rectangle" }], box.contour.plateShape ?? "cutout");
        if (document.activeElement !== offset)
            offset.value = String(box.contour.widthMm);
        offsetValue.textContent = `${box.contour.widthMm} mm`;
        for (const el of [shapeLabel, plateShape.el, offsetLabel, offsetRow])
            el.hidden = !plate;
        contourColors.el.classList.toggle("disabled", !plate);
    }
    return { showBoxSettings, closePopover: () => openPopover(null) };
}
