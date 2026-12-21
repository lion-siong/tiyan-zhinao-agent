export default function ({parentElement, data, setTriggerValue}) {
  const root = parentElement.querySelector(".atlas");
  const get = s => root.querySelector(s);
  const canvas = get("canvas");
  const ctx = canvas.getContext("2d");
  const all = new Map(data.nodes.map(n => [n.id, n]));
  const palette = {"论文":"#68c8ff","研究主题":"#66ebda","研究人群":"#a6a8ff",
    "研究方法":"#f4a5da","干预方式":"#ffc183","结局指标":"#b5e888","研究结局":"#f5df92","证据":"#92a9d8"};
  const theme = get("#topic"), year = get("#year"), type = get("#kind");
  const input = get("input"), matches = get(".matches");
  const fullscreen = get("[data-fullscreen]"), panels = get("[data-panels]");
  const mode = get(".mode"), details = get(".inspector-body");
  let focus = null, relation = null, nodes = [], edges = [], points = [], locations = new Map();
  let yaw = -.22, pitch = .16, zoom = 1, width = 0, height = 0, drag = null;
  const TAU = 2 * Math.PI, GOLD = Math.PI * (3 - Math.sqrt(5));
  const isNativeFullscreen = () => root.getRootNode().fullscreenElement === root;
  let viewportFallback = false;

  function updateFullscreen() {
    const expanded = isNativeFullscreen() || viewportFallback;
    root.classList.toggle("is-expanded", expanded);
    fullscreen.setAttribute("aria-pressed", String(expanded));
    fullscreen.textContent = expanded ? "退出全屏" : "全屏视图";
  }
  async function exitFullscreen() {
    if (isNativeFullscreen()) await document.exitFullscreen();
    viewportFallback = false;
    updateFullscreen();
  }
  fullscreen.onclick = async () => {
    if (isNativeFullscreen() || viewportFallback) {
      await exitFullscreen();
      return;
    }
    try {
      await root.requestFullscreen();
    } catch {
      viewportFallback = true;
    }
    updateFullscreen();
  };
  panels.onclick = () => {
    const collapsed = root.classList.toggle("panels-collapsed");
    panels.setAttribute("aria-pressed", String(collapsed));
    panels.textContent = collapsed ? "展开面板" : "收起面板";
  };
  const escapeFullscreen = event => {
    if (event.key !== "Escape" || !(isNativeFullscreen() || viewportFallback)) return;
    event.preventDefault();
    exitFullscreen();
  };
  document.addEventListener("fullscreenchange", updateFullscreen);
  document.addEventListener("keydown", escapeFullscreen);

  function el(tag, text, parent) {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    if (parent) parent.append(node);
    return node;
  }
  function options(select, pairs, first) {
    select.replaceChildren(new Option(first, ""));
    for (const [value, label] of pairs) select.add(new Option(label, value));
  }
  options(theme, data.nodes.filter(n => n.type === "研究主题").map(n => [n.id,n.label]), "全部主题");
  options(year, [...new Set(data.nodes.filter(n => n.type === "论文").map(n => n.year || "未记录"))]
    .sort().reverse().map(y => [y,y]), "全部年份");
  options(type, Object.keys(palette).filter(t => data.nodes.some(n => n.type === t)).map(t => [t,t]), "全部类型");

  function filter() {
    const papers = new Set(data.nodes.filter(n => n.type === "论文" &&
      (!theme.value || n.topics.includes(theme.value)) &&
      (!year.value || (n.year || "未记录") === year.value)).flatMap(n => n.papers));
    nodes = data.nodes.filter(n => n.papers.some(id => papers.has(id)) &&
      (!type.value || n.type === type.value) &&
      (!theme.value || n.type !== "研究主题" || n.id === theme.value));
    const ids = new Set(nodes.map(n => n.id));
    edges = data.edges.filter(e => ids.has(e.source) && ids.has(e.target) && e.papers.some(id => papers.has(id)))
      .map(e => ({...e, refs:e.refs.filter(id => papers.has(data.refs[id].document_id))}));
    if (!ids.has(focus)) focus = null;
    relation = null;
    get("[data-metric=paper]").textContent = nodes.filter(n => n.type === "论文").length;
    get("[data-metric=node]").textContent = nodes.length;
    get("[data-metric=edge]").textContent = edges.length;
    get("[data-metric=citation]").textContent = edges.filter(e => e.relation === "论文引用").length;
    const ranking = get(".citation-ranking");
    ranking.replaceChildren();
    const visibleRanks = data.ranking.filter(item => ids.has(item.id));
    if (!visibleRanks.length) el("small", "没有可显示的引用排名", ranking);
    for (const score of visibleRanks) {
      const paper = all.get(score.id);
      const button = el("button", (paper.cornerstone ? "基石 · " : "") + paper.label, ranking);
      button.type = "button";
      button.onclick = () => select(score.id);
      el("small", `PageRank ${score.pagerank.toFixed(4)} · 度 ${score.degree.toFixed(3)} · 被引 ${score.in_degree}`, ranking);
    }
    const dist = get(".distribution");
    dist.replaceChildren();
    for (const [label, color] of Object.entries(palette)) {
      const count = nodes.filter(n => n.type === label).length;
      if (!count) continue;
      const row = el("div", null, dist); row.className = "dist-row";
      const name = el("span", label, row); name.style.color = color;
      el("strong", count, row);
      const fill = el("span", null, el("i", null, row));
      fill.style.cssText = `width:${100 * count / nodes.length}%;background:${color}`;
    }
    updateMatches(); layout(); inspect(); draw();
  }
  function sphere(i, total) {
    const z = 1 - 2 * (i + .5) / total, r = Math.sqrt(1 - z*z);
    return [r*Math.cos(i*GOLD), r*Math.sin(i*GOLD), z];
  }
  function layout() {
    locations.clear();
    const groups = new Map();
    const incident = edges.filter(e => e.source === focus || e.target === focus);
    const neighbors = [...new Set(incident.map(e => e.source === focus ? e.target : e.source))];
    // Cluster around the first recorded theme, with all theme links retained.
    for (const n of nodes) {
      const primary = theme.value || n.topics[0] || "";
      if (!groups.has(primary)) groups.set(primary, []);
      groups.get(primary).push(n);
    }
    const spread = groups.size === 1 ? .98 : .54;
    [...groups.entries()].forEach(([id, group], g) => {
      const center = sphere(g, groups.size);
      group.forEach((n, i) => {
        const shell = sphere(i, group.length);
        const p = n.id === id ? center.map(x => x*.76) :
          center.map((x,j) => x*(1-spread*.73) + shell[j]*spread);
        locations.set(n.id, focus ? p.map(x => x*1.09) : p);
      });
    });
    if (focus) {
      locations.set(focus, [0,0,0]);
      neighbors.forEach((id,i) => {
        const a = i * TAU / neighbors.length - Math.PI/2;
        const r = neighbors.length > 18 && i%2 ? .55 : .83;
        locations.set(id,[Math.cos(a)*r,Math.sin(a)*r,0]);
      });
    }
  }
  function transform(v, radial, active) {
    const [x,y,z] = v, ca = Math.cos(yaw), sa = Math.sin(yaw);
    const cb = Math.cos(pitch), sb = Math.sin(pitch);
    const a = active ? x : x*ca+z*sa, b = active ? z : z*ca-x*sa;
    const c = active ? y : y*cb-b*sb, depth = active ? z : y*sb+b*cb;
    const perspective = 3.3/(3.3-depth);
    return {x:width/2+a*radial*perspective, y:height/2+c*radial*perspective, depth};
  }
  function draw() {
    if (!width || !height) return;
    ctx.clearRect(0,0,width,height);
    const r = Math.min(width,height) * Math.min(.39, .19+Math.sqrt(nodes.length)*.027) * zoom;
    ctx.strokeStyle = "#a0d8ff23";
    for (let i=1;i<=3;i++) {
      ctx.beginPath(); ctx.ellipse(width/2,height/2,r*i/3,r*i/3,0,0,TAU); ctx.stroke();
    }
    if (!nodes.length) {
      points = [];
      ctx.fillStyle="#c2d6ed"; ctx.textAlign="center"; ctx.font="15px system-ui";
      ctx.fillText("当前筛选没有节点",width/2,height/2); return;
    }
    const active = new Set(focus ? [focus] : []);
    if (focus) for (const e of edges)
      if (e.source === focus || e.target === focus) { active.add(e.source); active.add(e.target); }
    points = nodes.map(n => ({n,...transform(locations.get(n.id),r,active.has(n.id))}))
      .sort((a,b) => a.depth-b.depth);
    const coordinates = new Map(points.map(p => [p.n.id,p]));
    for (const e of edges) {
      const highlighted = e.source === focus || e.target === focus;
      const citation = e.relation === "论文引用";
      ctx.strokeStyle = e === relation || (citation && (!focus || highlighted)) ? "#fece81" : highlighted ? "#73d9ff95" : focus ? "#42618420" : "#7599c320";
      ctx.lineWidth = e === relation || (citation && (!focus || highlighted)) ? 2 : 1;
      const a=coordinates.get(e.source), b=coordinates.get(e.target);
      ctx.beginPath(); ctx.moveTo(a.x,a.y); ctx.lineTo(b.x,b.y); ctx.stroke();
      if(citation && (!focus || highlighted)) {
        const angle = Math.atan2(b.y-a.y,b.x-a.x), xx = b.x-11*Math.cos(angle), yy=b.y-11*Math.sin(angle);
        ctx.beginPath(); ctx.moveTo(xx-7*Math.cos(angle-.5),yy-7*Math.sin(angle-.5)); ctx.lineTo(xx,yy);
        ctx.lineTo(xx-7*Math.cos(angle+.5),yy-7*Math.sin(angle+.5)); ctx.stroke();
      }
    }
    for (const p of points) {
      const prominent = p.n.type === "研究主题" || p.n.type === "论文";
      const size = p.n.id === focus ? 11 : Math.max(2.2,(p.n.cornerstone ? 8 : prominent ? 5 : 3.2)+p.depth*1.3);
      ctx.globalAlpha = focus && !active.has(p.n.id) ? .14 : .95;
      ctx.fillStyle = p.n.cornerstone ? "#fece81" : palette[p.n.type];
      if (prominent || active.has(p.n.id)) { ctx.shadowColor=ctx.fillStyle; ctx.shadowBlur=12; }
      ctx.beginPath(); ctx.arc(p.x,p.y,size,0,TAU); ctx.fill(); ctx.shadowBlur=0;
    }
    ctx.globalAlpha=1; ctx.font="11px system-ui"; ctx.textAlign="left";
    const placed=[];
    for (const p of [...points].reverse()) {
      if (focus ? !active.has(p.n.id) : p.n.type !== "研究主题" && !p.n.cornerstone) continue;
      const text = Array.from(p.n.label).slice(0,p.n.id === focus ? 30 : 13).join("");
      const box=[Math.max(4,Math.min(width-ctx.measureText(text).width-8,p.x+10)),p.y-9,ctx.measureText(text).width+6];
      if (p.n.id !== focus && placed.some(b => Math.abs(b[1]-box[1])<15 && box[0]<b[0]+b[2] && b[0]<box[0]+box[2])) continue;
      placed.push(box); ctx.fillStyle="#091729dd"; ctx.fillRect(box[0]-3,box[1]-11,box[2],15);
      ctx.fillStyle="#e7f4ff"; ctx.fillText(text,box[0],box[1]);
    }
  }
  function inspect() {
    details.replaceChildren();
    mode.textContent = focus ? "聚焦视图 · 一跳邻居" : "全局视图 · 按主题聚簇";
    if (!focus) {
      el("strong","选择论文或研究节点",details);
      el("p","点击球面上的节点，或搜索题名和概念。聚焦后可查看关系及原文来源。",details);
      return;
    }
    const n = all.get(focus);
    el("small",n.type+(n.year ? " · "+n.year : ""),details);
    el("strong",n.label,details);
    if (n.cornerstone) el("small", "基石论文", details);
    if(n.description) el("p",n.description,details);
    const incident = edges.filter(e => e.source === focus || e.target === focus);
    el("small",`可见关系 · ${incident.length}`,details);
    const list = el("div",null,details); list.className="relations";
    for (const e of incident) {
      const other = all.get(e.source === focus ? e.target : e.source);
      const direction = e.relation === "论文引用" ? (e.source === focus ? " → " : " ← ") : " · ";
      const button=el("button",e.relation+direction+other.label,list);
      button.type="button"; button.setAttribute("aria-pressed",e === relation);
      button.onclick=() => { relation=e; inspect(); draw(); };
    }
    if (!incident.length) el("p","当前筛选下没有相连的节点。",details);
    if (!relation) return;
    if (relation.origin) el("small", relation.origin, details).className = "citation-origin";
    for (const id of relation.refs) {
      const ref=data.refs[id], card=el("section",null,details); card.className="evidence-card";
      el("strong",ref.document_title,card);
      el("small",`${ref.source_type} · ${ref.location}${ref.section_hint ? " · "+ref.section_hint : ""}`,card);
      el("small",`证据 ID · ${ref.chunk_id}`,card);
      el("p",ref.quote,card);
      const open=el("button",ref.source_type === "全文" ? "定位原文" : "查看来源",card);
      open.type="button";
      open.onclick=async () => {
        await exitFullscreen();
        setTriggerValue("source",id);
      };
    }
    details.append(list);
  }
  function select(id) { focus=id; relation=null; zoom=1; layout(); inspect(); draw(); }
  function updateMatches() {
    matches.replaceChildren();
    const q=input.value.trim().toLocaleLowerCase();
    if (!q) return;
    const found = nodes.filter(n => n.label.toLocaleLowerCase().includes(q)).slice(0,10);
    for (const n of found) {
      const button=el("button",n.type+" · "+n.label,matches);
      button.type="button"; button.onclick=() => { input.value=""; updateMatches(); select(n.id); };
    }
  }
  input.oninput=updateMatches;
  input.onkeydown=e => { if(e.key==="Enter") matches.firstElementChild?.click(); };
  for(const control of [theme,year,type]) control.onchange=filter;
  get("[data-reset]").onclick=() => { yaw=-.22; pitch=.16; select(null); };
  for(const button of root.querySelectorAll("[data-zoom]"))
    button.onclick=() => { zoom=Math.max(.55,Math.min(2.6,zoom*Number(button.dataset.zoom))); draw(); };
  canvas.onpointerdown=e => { drag={x:e.clientX,y:e.clientY,total:0}; canvas.setPointerCapture(e.pointerId); };
  canvas.onpointermove=e => {
    if(!drag) return;
    const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
    drag={x:e.clientX,y:e.clientY,total:drag.total+Math.abs(dx)+Math.abs(dy)};
    if(drag.total>4) { yaw+=dx*.012; pitch+=dy*.012; draw(); }
  };
  canvas.onpointercancel=() => {drag=null;};
  canvas.onpointerup=e => {
    if(drag && drag.total<=4) {
      const rect=canvas.getBoundingClientRect(), x=e.clientX-rect.left,y=e.clientY-rect.top;
      const nearest=points.map(p => [Math.hypot(p.x-x,p.y-y),p]).sort((a,b)=>a[0]-b[0])[0];
      if(nearest && nearest[0]<14) {
        select(nearest[1].n.id);
      } else if(focus) {
        const byId = new Map(points.map(p => [p.n.id,p]));
        let distance = 7;
        for (const edge of edges) {
          if(edge.source !== focus && edge.target !== focus) continue;
          const a=byId.get(edge.source), b=byId.get(edge.target);
          if(!a || !b) continue;
          const dx=b.x-a.x,dy=b.y-a.y, length=dx*dx+dy*dy;
          if(!length) continue;
          const t=((x-a.x)*dx+(y-a.y)*dy)/length;
          if(t < .04 || t > .96) continue;
          const d=Math.hypot(x-a.x-t*dx,y-a.y-t*dy);
          if(d<distance) { distance=d; relation=edge; }
        }
        if(distance<7) { inspect(); draw(); }
      }
    }
    drag=null;
  };
  canvas.onwheel=e => { e.preventDefault(); zoom=Math.max(.55,Math.min(2.6,zoom*Math.exp(-e.deltaY*.001))); draw(); };
  canvas.onkeydown=e => {
    if(!e.key.startsWith("Arrow")) return;
    e.preventDefault(); yaw+=(e.key==="ArrowRight"?1:e.key==="ArrowLeft"?-1:0)*.13;
    pitch+=(e.key==="ArrowDown"?1:e.key==="ArrowUp"?-1:0)*.13; draw();
  };
  const observer=new ResizeObserver(() => {
    ({width,height}=canvas.getBoundingClientRect());
    const dpr=Math.min(2,devicePixelRatio||1);
    canvas.width=Math.round(width*dpr); canvas.height=Math.round(height*dpr);
    ctx.setTransform(dpr,0,0,dpr,0,0); draw();
  });
  observer.observe(canvas);
  filter();
  return () => {
    observer.disconnect();
    document.removeEventListener("fullscreenchange", updateFullscreen);
    document.removeEventListener("keydown", escapeFullscreen);
  };
}
