(() => {
  const dark = window.matchMedia("(prefers-color-scheme: dark)");
  const figures = [...document.querySelectorAll(".chart")].map((node) => ({
    node, source: node.querySelector("script").textContent,
  }));

  // Replace colour names such as "$ink" with this mode's value.
  const paint = (value, mode) => {
    if (typeof value === "string" && value[0] === "$") {
      const [name, opacity] = value.slice(1).split("@");
      if (!COLORS[name]) return value;
      const alpha = opacity ? Math.round(opacity * 255).toString(16).padStart(2, "0") : "";
      return COLORS[name][mode] + alpha;
    }
    if (Array.isArray(value)) return value.map((item) => paint(item, mode));
    if (value && typeof value === "object") {
      return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, paint(v, mode)]));
    }
    return value;
  };

  const axis = {
    gridcolor: "$grid", linecolor: "$axis", zerolinecolor: "$axis", automargin: true,
    tickfont: { color: "$muted", size: 12 }, title: { font: { color: "$muted", size: 12 }, standoff: 8 },
    fixedrange: true,
  };
  const merge = (base, extra) => {
    const out = { ...base };
    for (const [key, value] of Object.entries(extra || {})) {
      const both = value && typeof value === "object" && !Array.isArray(value) && out[key];
      out[key] = both ? merge(out[key], value) : value;
    }
    return out;
  };
  const common = {
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)", hovermode: "x unified",
    font: { family: "system-ui, -apple-system, 'Segoe UI', sans-serif", size: 13, color: "$ink" },
    hoverlabel: { bgcolor: "$surface", bordercolor: "$axis", font: { color: "$ink" } },
    margin: { l: 8, r: 8, t: 28, b: 8 }, dragmode: false,
    legend: { orientation: "h", y: 1.02, yanchor: "bottom", x: 0, font: { color: "$muted" } },
    xaxis: { ...axis, showgrid: false }, yaxis: axis,
  };

  const draw = ({ node, source }) => {
    const mode = dark.matches ? 1 : 0;
    const figure = JSON.parse(source);
    Plotly.react(node, paint(figure.data, mode), paint(merge(common, figure.layout), mode), {
      displayModeBar: false, responsive: true,
    });
  };

  // Draw charts as they come into view, which keeps phones quick.
  const seen = new IntersectionObserver((entries) => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      seen.unobserve(entry.target);
      const figure = figures.find((f) => f.node === entry.target);
      figure.drawn = true;
      draw(figure);
    }
  }, { rootMargin: "400px" });
  figures.forEach((f) => seen.observe(f.node));
  dark.addEventListener("change", () => figures.filter((f) => f.drawn).forEach(draw));

  // Keep explanations on screen, even inside scrolling tables.
  for (const term of document.querySelectorAll(".term")) {
    const place = () => {
      const tip = term.querySelector(".tip");
      const box = term.getBoundingClientRect();
      tip.style.left = `${Math.max(8, Math.min(box.left, innerWidth - tip.offsetWidth - 8))}px`;
      const below = box.bottom + 6;
      const fits = below + tip.offsetHeight < innerHeight;
      tip.style.top = `${fits ? below : box.top - tip.offsetHeight - 6}px`;
    };
    term.addEventListener("mouseenter", place);
    term.addEventListener("focus", place);
  }
})();
