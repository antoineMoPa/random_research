function initializeArchitecture() {
  const imageSources = new Map([...document.querySelectorAll("img[data-report-asset]")]
    .map(image => [image.dataset.reportAsset, image.getAttribute("src")]));
  const imageSource = path => imageSources.get(path) || path;
  const root = document.getElementById("architecture");
  const explorer = root.querySelector(".arch-explorer");
  const graph = explorer.querySelector(".arch-graph");
  const canvas = graph.querySelector("canvas");
  const context = canvas.getContext("2d");
  const reference = root.querySelector(".arch-reference");
  const example = explorer.querySelector(".arch-example");
  const stageTitle = explorer.querySelector("#arch-selected-stage");
  const steps = explorer.querySelector(".arch-steps");
  const selected = explorer.querySelector(".arch-selected");
  const routes = [...explorer.querySelectorAll("[data-route]")];
  const nodes = Object.fromEntries([...graph.querySelectorAll("[data-node]")].map(node => [node.dataset.node, node]));
  const preview = Object.fromEntries([...graph.querySelectorAll("[data-preview]")].map(img => [img.dataset.preview, img]));
  const outputRoute = graph.querySelector("[data-output-route]");
  const stages = Object.fromEntries([...reference.querySelectorAll("[data-stage]")].map(stage => [
    stage.dataset.stage,
    { name: stage.querySelector("h3").textContent, layers: [...stage.querySelectorAll(".arch-layer")] },
  ]));

  const branches = { rgb: "image", image: "image", voxels: "field", field: "field" };
  const edges = [
    ["rgb", "image", "image"], ["image", "latent", "image"],
    ["voxels", "field", "field"], ["field", "latent", "field"],
    ["latent", "planes", "shared"], ["planes", "rgba", "shared"], ["rgba", "output", "shared"],
  ];
  let route = "both";
  let output = "image";
  let stage = "image";

  function draw() {
    if (!context) return;
    const area = graph.getBoundingClientRect();
    const pixelRatio = window.devicePixelRatio || 1;
    canvas.width = Math.round(area.width * pixelRatio);
    canvas.height = Math.round(area.height * pixelRatio);
    context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
    context.lineWidth = 1.6;

    const colors = getComputedStyle(graph);
    for (const [from, to, branch] of edges) {
      const source = nodes[from].getBoundingClientRect();
      const target = nodes[to].getBoundingClientRect();
      const x1 = source.right - area.left + 1;
      const y1 = source.top + source.height / 2 - area.top;
      const x2 = target.left - area.left - 3;
      const inputOffset = to === "latent" ? (branch === "image" ? -12 : 12) : 0;
      const y2 = target.top + target.height / 2 - area.top + inputOffset;
      const middle = (x1 + x2) / 2;
      const muted = route !== "both" && branch !== "shared" && branch !== route;
      const color = colors.getPropertyValue(`--${branch}`).trim();
      context.globalAlpha = muted ? .16 : .9;
      context.strokeStyle = context.fillStyle = color;
      context.beginPath();
      context.moveTo(x1, y1);
      context.bezierCurveTo(middle, y1, middle, y2, x2 - 4, y2);
      context.stroke();
      context.beginPath();
      context.moveTo(x2, y2);
      context.lineTo(x2 - 5, y2 - 3);
      context.lineTo(x2 - 5, y2 + 3);
      context.fill();
    }
  }

  function showPreviews() {
    const sample = example.selectedOptions[0];
    if (!sample) return;
    preview.rgb.src = imageSource(sample.dataset.file);
    const suffix = sample.dataset.file.slice(sample.dataset.file.lastIndexOf("."));
    preview.voxels.src = imageSource(`Target-${sample.value}-0${suffix}`);
    preview.output.src = imageSource(`${output === "image" ? "Image" : "Field"}-${sample.value}-0${suffix}`);
    outputRoute.textContent = output === "image" ? "From RGB" : "From voxels";
  }

  function updateGraph() {
    for (const button of routes) {
      button.setAttribute("aria-pressed", button.dataset.route === route);
    }
    for (const [id, node] of Object.entries(nodes)) {
      node.setAttribute("aria-pressed", id === stage);
      node.classList.toggle("is-muted", route !== "both" && branches[id] && branches[id] !== route);
    }
    showPreviews();
    draw();
  }

  function selectStage(id, initialLayer = 0) {
    stage = id;
    const { name, layers } = stages[id];
    stageTitle.textContent = name;
    const buttons = layers.map(layer => {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = layer.querySelector("h4").textContent;
      button.addEventListener("click", () => selectLayer(button, layer));
      return button;
    });

    function selectLayer(button, layer) {
      for (const item of buttons) item.setAttribute("aria-pressed", item === button);
      const detail = layer.cloneNode(true);
      if (layers.length > 1) detail.querySelector("h4").remove();
      selected.replaceChildren(detail);
    }

    steps.replaceChildren(...(layers.length > 1 ? buttons : []));
    selectLayer(buttons[initialLayer], layers[initialLayer]);
    updateGraph();
  }

  for (const [id, node] of Object.entries(nodes)) {
    node.addEventListener("click", () => {
      if (branches[id]) {
        output = branches[id];
        if (route !== "both") route = output;
      }
      selectStage(id, id === "image" || id === "field" ? 1 : 0);
    });
  }
  for (const button of routes) {
    button.addEventListener("click", () => {
      route = button.dataset.route;
      if (route !== "both") {
        output = route;
        if (branches[stage] && branches[stage] !== route) {
          selectStage(route, 1);
          return;
        }
      }
      updateGraph();
    });
  }
  example.addEventListener("change", showPreviews);
  explorer.hidden = false;
  selectStage("image", 1);
  reference.open = false;
  new ResizeObserver(draw).observe(graph);
}
if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", initializeArchitecture, { once: true });
} else {
  initializeArchitecture();
}
