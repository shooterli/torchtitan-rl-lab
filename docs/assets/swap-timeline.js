"use strict";

// Virtual ticks. A is already admitted, B arrives at or after the load request.
function swapTimeline(remaining, prefetch, load, delay) {
  const times = [remaining, prefetch, load, delay];
  if (remaining < 1 || !times.every(t => Number.isSafeInteger(t) && t >= 0) ||
      !Number.isSafeInteger(remaining + prefetch + load + delay)) {
    throw new RangeError("Expected nonnegative integer ticks and positive remaining work");
  }
  const arrival = prefetch + delay;
  function schedule(hot) {
    const crosses = hot && remaining > prefetch;
    const start = hot ? prefetch : Math.max(prefetch, remaining);
    const end = start + load;
    const finish = remaining + (crosses ? load : 0);
    const admit = Math.max(arrival, end);
    return {start, end, finish, admit, wait: admit - arrival,
            oldVersions: [7, crosses ? 8 : 7], newVersions: [8, 8]};
  }
  const drain = schedule(false);
  const swap = schedule(true);
  return {arrival, drain, swap, saved: drain.wait - swap.wait, penalty: swap.finish - drain.finish};
}

if (typeof module !== "undefined") module.exports = swapTimeline;

function mountSwapTimeline(root) {
  const controls = [
    ["旧请求 A 剩余工作", 12, 1, 24],
    ["权重预取时长", 4, 0, 16],
    ["加载暂停时长", 3, 0, 12],
    ["B 在预取结束后多久到达", 1, 0, 24]
  ];
  root.innerHTML = `
    <div class="st-head"><strong>CPU 预取与权重切换</strong><button type="button">恢复示例</button></div>
    <div class="st-controls">${controls.map(([label, value, min, max]) =>
      `<label>${label}<output>${value}</output>
        <input type="range" min="${min}" max="${max}" value="${value}" aria-label="${label}">
      </label>`).join("")}</div>
    <div class="st-key">
      <span><i class="st-read"></i>预取</span><span><i class="st-load"></i>加载</span>
      <span><i class="st-work"></i>A 生成</span><span><i class="st-wait"></i>B 等待</span>
    </div>
    <div class="st-plots" aria-hidden="true"></div>
    <div class="st-result" aria-live="polite" aria-atomic="true"></div>`;
  const sliders = [...root.querySelectorAll("input")];
  const plots = root.querySelector(".st-plots");
  const result = root.querySelector(".st-result");
  function render() {
    const values = sliders.map(input => {
      input.previousElementSibling.value = input.value;
      return input.valueAsNumber;
    });
    const [remaining, prefetch] = values;
    const {arrival, drain, swap, saved, penalty} = swapTimeline(...values);
    const limit = Math.max(drain.admit, swap.finish);
    const pct = t => (100 * t / limit) + "%";
    function bar(kind, start, end) {
      if (start === end) return "";
      return `<i class="st-${kind}" style="left:${pct(start)};width:${pct(end - start)}"></i>`;
    }
    function row(label, bars, finish) {
      return `<div class="st-row"><span>${label}</span><div class="st-track">${bars}
        <b style="left:${pct(finish)}"></b></div><span>t=${finish}</span></div>`;
    }
    function chart(title, s) {
      const a = remaining > s.start
        ? bar("work", 0, s.start) + bar("work", s.end, s.finish)
        : bar("work", 0, remaining);
      return `<div class="st-caption"><strong>${title}</strong>
        <span>A 版本 ${s.oldVersions.join(" → ")} · B 等待 ${s.wait}</span></div>
        ${row("权重就绪", bar("read", 0, prefetch) + bar("load", s.start, s.end), s.end)}
        ${row("A 完成", a, s.finish)}
        ${row("B 接纳", bar("wait", arrival, s.admit), s.admit)}`;
    }
    plots.innerHTML = chart("等 A 结束", drain) + chart("热切换", swap) +
      `<div class="st-axis">共用时间轴 0 – ${limit} · B 到达 t=${arrival} · 单位为虚拟刻度</div>`;
    const detail = s => `权重就绪 ${s.end}，A 完成 ${s.finish}，B 接纳 ${s.admit}，等待 ${s.wait}`;
    result.innerHTML = `<strong>热切换后，B ${saved ? "少等 " + saved + " 个刻度" : "等待不变"}，A ${penalty ? "晚 " + penalty + " 个刻度完成" : "完成时间不变"}。</strong>
      <div class="st-access">B 在 ${arrival} 到达。等 A 结束时，${detail(drain)}。热切换时，${detail(swap)}。A 的版本从 7 到 ${swap.oldVersions[1]}。</div>`;
  }
  root.addEventListener("input", render);
  root.querySelector("button").addEventListener("click", () => {
    sliders.forEach((input, i) => { input.value = controls[i][1]; });
    render();
  });
  render();
  root.hidden = false;
}

if (typeof document !== "undefined") {
  const root = document.getElementById("swap-timeline");
  if (root) mountSwapTimeline(root);
}
