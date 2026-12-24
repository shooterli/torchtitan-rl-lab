"use strict";

function setupCatalog() {
  const topics = document.querySelector(".topics");
  const search = document.querySelector(".search");
  const input = search.querySelector("input");
  const count = document.querySelector("#count");
  const empty = document.querySelector("#empty");
  const filters = [
    ["全部笔记", "", "M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z"],
    ["训练与调度", "rollout-scheduling policy-lag truncation-reward session-drain group-versions hot-swap", "M3 6h12m4 0h2M3 12h4m4 0h10M3 18h10m4 0h4M15 4v4h4V4zM7 10v4h4v-4zM13 16v4h4v-4z"],
    ["CPU 实验", "cpu-scheduling cpu-worker-sweep cpu-sync-latency cpu-sync-overlap cpu-weight-stages cpu-rollout-pipeline exclusive-pipeline shared-rate shared-dependencies trainer-resource swap-timeline", "M9 3h6m-5 0v7L4 20q0 1 1 1h14q1 0 1-1l-6-10V3M8 14h8"],
    ["权重同步", "weight-sync weight-transport pull-failure weight-read-deadline batched-weight-read delta-pull-plan gpu-fetch-chunks cpu-prefetch-storage prefetch-drain close-retry policy-version-load", "M3 7h18l-4-4M21 17H3l4 4"],
    ["显存与并行", "flux-parallelism activation-offload offload-prefetch kv-page-rule native-generator-cap", "M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3"],
    ["测量与复现", "throughput run-records checkpoint-retention async-metrics native-cap-plan", "M3 3v18h18M8 16v-4m5 4V6m5 10V9"]
  ];
  const rows = Array.from(document.querySelectorAll(".catalog tbody tr"), row => {
    const link = row.querySelector("a");
    const slug = link.pathname.split("/").pop().replace(/\.(md|html)$/, "");
    const topic = filters.findIndex(([, list]) => list.split(" ").includes(slug));
    return { row, topic, text: (row.textContent + " " + slug).toLowerCase() };
  });
  if (!rows.length) return;
  let selected = 0;
  const buttons = filters.map(([name, , path], index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.innerHTML = '<svg aria-hidden="true" viewBox="0 0 24 24" width="19" height="19" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="' + path + '"/></svg>';
    button.append(name, document.createElement("span"));
    button.onclick = () => {
      const notes = document.querySelector("#notes");
      const scrolled = notes.getBoundingClientRect().top < 0;
      selected = index;
      update();
      if (scrolled) notes.scrollIntoView();
    };
    topics.append(button);
    return button;
  });
  function update() {
    const terms = input.value.trim().toLowerCase().split(/\s+/);
    const totals = filters.map(() => 0);
    for (const { row, topic, text } of rows) {
      const match = terms.every(term => text.includes(term));
      if (match) {
        totals[0]++;
        if (topic > 0) totals[topic]++;
      }
      row.hidden = !match || (selected !== 0 && selected !== topic);
    }
    buttons.forEach((button, index) => {
      button.setAttribute("aria-pressed", String(index === selected));
      button.lastElementChild.textContent = totals[index];
    });
    count.textContent = totals[selected] + " 篇";
    empty.hidden = totals[selected] > 0;
  }
  input.addEventListener("input", update);
  empty.querySelector("button").onclick = () => {
    selected = 0;
    input.value = "";
    update();
    input.focus();
  };
  topics.hidden = search.hidden = false;
  update();
}

function setupOutline() {
  const aside = document.querySelector("aside");
  const headings = [...document.querySelectorAll("article h2[id]")];
  if (headings.length < 2) return;
  const panel = aside.querySelector("details");
  const compact = matchMedia("(max-width: 960px)");
  panel.open = !compact.matches;
  compact.addEventListener("change", () => { panel.open = !compact.matches; });
  const links = headings.map(heading => {
    const link = document.createElement("a");
    link.textContent = heading.textContent;
    link.href = "#" + encodeURIComponent(heading.id);
    aside.querySelector("nav").append(link);
    return link;
  });
  aside.hidden = false;
  function highlight() {
    let active = -1;
    headings.forEach((section, i) => {
      if (section.getBoundingClientRect().top < 135) active = i;
    });
    links.forEach((link, i) => {
      if (i === active) link.setAttribute("aria-current", "location");
      else link.removeAttribute("aria-current");
    });
  }
  window.addEventListener("scroll", highlight, { passive: true });
  highlight();
}

// Illustrative mesh only. It does not encode benchmark results.
function drawSurface(canvas) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.scale(2, 2);
  const peak = (x, y) => Math.exp(-x*x - y*y);
  function project(i, j) {
    const u = i/54, v = j/44;
    const z = 146*peak((u-.59)/.22, (v-.36)/.29)
      + 70*peak((u-.25)/.18, (v-.67)/.28)
      + 45*peak((u-.98)/.24, (v-.8)/.29)
      - 28*peak((u-.55)/.17, (v-.85)/.19);
    return [14 + 345*u + 182*v, 165 - 80*u + 129*v - z];
  }
  for (let x=15; x<552; x+=17) {
    for (let y=24; y<300; y+=17) {
      ctx.fillStyle = "#c5d6f8";
      ctx.fillRect(x, y, 1.6, 1.6);
    }
  }
  // Draw back to front so the nearer slopes occlude the distant ones.
  ctx.lineJoin = "round";
  for (let j=0; j<44; j++) {
    const points = Array.from({length:55}, (_,i) => project(i,j));
    const next = points.map((_,i) => project(i,j+1));
    ctx.beginPath();
    points.concat([...next].reverse()).forEach(p => ctx.lineTo(...p));
    ctx.closePath();
    ctx.fillStyle = "#f0f5ff";
    ctx.fill();
    ctx.strokeStyle = j%4 === 0 ? "#164edb" : "#5586ee";
    ctx.lineWidth = j%4 === 0 ? 1.25 : .8;
    ctx.beginPath();
    points.forEach(p => ctx.lineTo(...p));
    ctx.stroke();
    points.forEach((p,i) => {
      ctx.strokeStyle = i%6 === 0 ? "#164edb" : "#739cf1";
      ctx.lineWidth = i%6 === 0 ? 1.25 : .75;
      ctx.beginPath();
      ctx.moveTo(...p);
      ctx.lineTo(...next[i]);
      ctx.stroke();
    });
  }
  ctx.beginPath();
  for (let i=0; i<=54; i++) ctx.lineTo(...project(i,44));
  ctx.strokeStyle = "#164edb";
  ctx.stroke();
}

if (document.querySelector(".catalog")) {
  setupCatalog();
  drawSurface(document.querySelector("canvas"));
} else {
  setupOutline();
}
