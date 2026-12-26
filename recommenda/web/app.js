"use strict";
const $ = id => document.getElementById(id);
const names = {popularity:"Popularity",collaborative:"Collaborative",content:"Content-based",factorization:"Matrix factorization",hybrid:"Weighted hybrid",ranked:"Selected ranker"};
const rankerNames = {popularity:"Popularity",hybrid:"Weighted hybrid",pairwise:"Pairwise logistic",boosted:"Gradient boosting",lambdamart:"LambdaMART"};
const palettes = [["#ece9ff","#5444a5"],["#e2f1fc","#2c608b"],["#e4f4ef","#276d58"],["#faecd9","#936529"],["#f4e7f4","#854886"],["#e8edf5","#52617e"],["#fce8e9","#9b4c58"]];
let overview, benchmark, profileId, offset=0, limit=18, total=0, recEpoch=0, catEpoch=0, activeTab="discover", detailItem=null;
let currentFeedback={liked:[],hidden:[]};
const titles=new Map();
const sessionKey="recommenda-local-profile";
let guest=localStorage.getItem(sessionKey);
if(!guest){guest="guest-"+(globalThis.crypto?.randomUUID?.()||Math.random().toString(36).slice(2));localStorage.setItem(sessionKey,guest)}
profileId=guest;
function node(tag,text,cls){const e=document.createElement(tag);if(text!==undefined)e.textContent=text;if(cls)e.className=cls;return e}
async function api(path,options){const r=await fetch(path,options);if(!r.ok){let detail;try{detail=(await r.json()).detail}catch{}throw Error(typeof detail==="string"?detail:"Request failed ("+r.status+")")}return r.json()}
function notice(message,kind=""){const e=$("notice");e.textContent=message;e.className="notice "+kind;e.hidden=!message}
function fmt(value,digits=3){return typeof value==="number"?value.toFixed(digits):"—"}
function pct(value,digits=1){return typeof value==="number"?(value*100).toFixed(digits)+"%":"—"}
function count(value){return typeof value==="number"?value.toLocaleString():"—"}
function elText(id,value){$(id).textContent=value}
function rankerName(name){const match=String(name||"").match(/^(\w+)_pop(\d+)$/);return match?(rankerNames[match[1]]||match[1])+" + "+match[2]+"% popularity":rankerNames[name]||name||"Ranker"}
function theme(mode){document.documentElement.dataset.theme=mode;localStorage.setItem("recommenda-theme",mode);const dark=mode==="dark";$("theme-toggle").textContent=dark?"☀":"☾";$("theme-toggle").setAttribute("aria-label",dark?"Switch to light theme":"Switch to dark theme")}
theme(localStorage.getItem("recommenda-theme")==="dark"?"dark":"light");
$("theme-toggle").onclick=()=>theme(document.documentElement.dataset.theme==="dark"?"light":"dark");
function show(tab){
  const meta={discover:["Discover","Explore recommendations and personalize your experience."],catalog:["Catalog","Find products and build your shopping preferences."],evaluate:["Model lab","Explore ranking quality, catalog coverage and evaluation diagnostics."]};
  if(!meta[tab])return;
  activeTab=tab;
  document.querySelectorAll(".page").forEach(e=>e.hidden=e.id!==tab);
  document.querySelectorAll(".nav").forEach(b=>{b.classList.toggle("active",b.dataset.tab===tab);b.setAttribute("aria-current",b.dataset.tab===tab?"page":"false")});
  elText("page-title",meta[tab][0]);elText("page-subtitle",meta[tab][1]);
  notice("");window.scrollTo({top:0,behavior:"instant"});
  if(tab==="catalog")loadCatalog();
  if(tab==="discover")loadRecs();
  if(tab==="evaluate")loadBenchmark()
}
function currencyPrice(item){
  if(typeof item.price!=="number")return "";
  const currency=overview?.dataset?.source?.currency||"USD";
  try{return new Intl.NumberFormat("en",{style:"currency",currency}).format(item.price)}catch{return item.price.toFixed(2)}
}
function visualFor(item,cls){
  const visual=node("div",undefined,cls);
  const cat=String(item.category||"Product");
  let hash=0;for(const ch of cat)hash=(hash*31+ch.charCodeAt(0))>>>0;
  const [bg,ink]=palettes[hash%palettes.length];
  const placeholder=node("div",undefined,"product-placeholder");
  placeholder.style.setProperty("--tile-bg",bg);placeholder.style.setProperty("--tile-ink",ink);
  const words=cat.match(/[\p{L}\p{N}]+/gu)||["Product"];
  const letters=(words.length>1?words.slice(0,2).map(w=>w[0]).join(""):words[0].slice(0,2)).toUpperCase();
  const glyph=node("span",letters,"glyph");glyph.setAttribute("aria-hidden","true");
  placeholder.append(glyph,node("span","Photo unavailable","photo-caption"));visual.append(placeholder);
  // Only use photos explicitly supplied by the original dataset. Never invent a product photo.
  try{const url=new URL(item.image_url);if(url.protocol==="https:"){const img=node("img");img.src=url.href;img.alt=item.title;img.loading="lazy";img.referrerPolicy="no-referrer";img.onload=()=>visual.classList.add("has-photo");img.onerror=()=>{img.remove();visual.classList.remove("has-photo")};visual.append(img)}}catch{}
  return visual
}
function productCard(item,isRec){
  titles.set(item.item_id,item.title);
  const card=node("article",undefined,"product");
  const visual=visualFor(item,"product-visual");
  if(isRec)visual.append(node("span","#"+item.rank,"rank-tag"+(item.rank<=3?" top-rank":"")));
  const body=node("div",undefined,"product-body");
  const cat=node("span",item.category||"Uncategorized","category-tag");cat.title=item.category||"Uncategorized";
  const heading=node("button",item.title,"product-name");heading.type="button";heading.title=item.title;heading.onclick=()=>openDetail(item);heading.setAttribute("aria-label","View product: "+item.title);
  body.append(cat,heading);
  if(item.description)body.append(node("p",item.description,"product-desc"));
  const meta=node("div",undefined,"product-meta"),price=currencyPrice(item);
  meta.append(node("span",price||"Price not listed",price?"price":"price-unavailable"));
  const details=node("button","Details →","detail-link");details.type="button";details.onclick=()=>openDetail(item);details.setAttribute("aria-label","Details for "+item.title);meta.append(details);body.append(meta);
  if(item.reason)body.append(node("div",item.reason,"reason"));
  const actions=node("div",undefined,"actions");
  for(const action of ["like","hide"]){
    const b=node("button",action==="like"?"♡ Like":"Hide","action "+action);
    b.type="button";b.dataset.itemId=item.item_id;b.dataset.action=action;
    b.addEventListener("click",async()=>{
      b.disabled=true;
      const saved=currentFeedback[action==="like"?"liked":"hidden"].includes(item.item_id);
      try{await setFeedback(item.item_id,saved?"clear":action)}finally{if(b.isConnected)b.disabled=false}
    });
    actions.append(b)
  }
  body.append(actions);card.append(visual,body);return card
}
function syncFeedbackButtons(){
  document.querySelectorAll(".action[data-item-id]").forEach(button=>{
    const liked=button.dataset.action==="like";
    const saved=currentFeedback[liked?"liked":"hidden"].includes(button.dataset.itemId);
    button.classList.toggle("is-active",saved);button.setAttribute("aria-pressed",String(saved));
    button.textContent=saved?(liked?"✓ Liked":"✓ Hidden"):(liked?"♡ Like":"Hide")
  });
  updateDetailButtons()
}
function renderItems(id,items,isRec){
  const grid=$(id);grid.replaceChildren(...items.map(item=>productCard(item,isRec)));grid.setAttribute("aria-busy","false");
  if(!items.length)grid.append(node("p","No eligible products found. Try another profile or search.","muted"));
  syncFeedbackButtons()
}
function loadingGrid(id){
  const grid=$(id);grid.setAttribute("aria-busy","true");
  if(!grid.querySelector(".product"))grid.replaceChildren(...Array.from({length:8},()=>node("div",undefined,"skeleton")))
}
function stopLoading(id){const grid=$(id);grid.setAttribute("aria-busy","false");grid.querySelectorAll(".skeleton").forEach(x=>x.remove())}
async function setFeedback(item_id,action){
  const user=profileId;
  try{
    const feedback=await api("/api/feedback",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({user_id:user,item_id,action})});
    if(user!==profileId)return false;
    currentFeedback=feedback;renderPreferences(feedback);syncFeedbackButtons();
    notice(action==="clear"?"Preference removed.":action==="like"?"Preference saved. Recommendations updated.":"Product hidden from recommendations.");
    if(activeTab==="discover")await loadRecs();
    return true
  }catch(e){notice(e.message,"error");return false}
}
function renderPreferences(feedback){
  const list=$("preferences");list.replaceChildren();
  elText("liked-count",count(feedback.liked.length));elText("hidden-count",count(feedback.hidden.length));
  for(const [kind,ids] of [["Liked",feedback.liked],["Hidden",feedback.hidden]]){
    for(const item of ids){const chip=node("span",kind+": "+(titles.get(item)||item),"pref"),b=node("button","×");b.setAttribute("aria-label","Remove preference for "+(titles.get(item)||item));b.onclick=()=>setFeedback(item,"clear");chip.append(b);list.append(chip)}
  }
  if(!list.children.length)list.append(node("p","No local preferences yet. Like or hide products to build this profile.","muted"))
}
function openDetail(item){
  detailItem=item;elText("detail-title",item.title);elText("detail-category",item.category||"Uncategorized");
  elText("detail-description",item.description||"The source dataset does not include a product description.");
  elText("detail-price",currencyPrice(item)||"Price not listed");
  const visual=visualFor(item,"detail-visual");visual.id="detail-visual";$("detail-visual").replaceWith(visual);
  const reason=$("detail-reason");reason.textContent=item.reason||"";reason.hidden=!item.reason;
  const signals=$("detail-signals");signals.replaceChildren();
  for(const [key,val] of Object.entries(item.signals||{})){if(typeof val==="number")signals.append(node("span",key.replaceAll("_"," ")+": "+fmt(val,3)))}
  updateDetailButtons();if(!$("product-dialog").open)$("product-dialog").showModal()
}
function updateDetailButtons(){
  if(!detailItem)return;
  const liked=currentFeedback.liked.includes(detailItem.item_id),hidden=currentFeedback.hidden.includes(detailItem.item_id);
  elText("detail-like",liked?"✓ Remove like":"♡ Like product");elText("detail-hide",hidden?"Remove hide":"Hide product")
}
$("close-detail").onclick=()=>$("product-dialog").close();
$("product-dialog").addEventListener("click",e=>{if(e.target===$("product-dialog")){const rect=e.target.getBoundingClientRect();if(e.clientX<rect.left||e.clientX>rect.right||e.clientY<rect.top||e.clientY>rect.bottom)e.target.close()}});
$("product-dialog").addEventListener("close",()=>{detailItem=null});
for(const action of ["like","hide"]){$("detail-"+action).onclick=async()=>{if(!detailItem)return;const item=detailItem.item_id,button=$("detail-"+action);button.disabled=true;try{await setFeedback(item,currentFeedback[action==="like"?"liked":"hidden"].includes(item)?"clear":action)}finally{button.disabled=false}}}
async function loadRecs(){
  const epoch=++recEpoch,user=profileId,method=$("method").value;loadingGrid("rec-grid");$("refresh").disabled=true;
  try{
    const d=await api("/api/recommendations/"+encodeURIComponent(user)+"?k=12&method="+method);
    if(epoch!==recEpoch||user!==profileId)return;
    currentFeedback=d.feedback;
    elText("metric-model",names[d.method]);elText("metric-history",count(d.history_size));elText("metric-latency",fmt(d.latency_ms,1)+" ms");
    elText("model-detail",d.cold_start?"Cold-start popularity fallback":d.method==="ranked"?"Validation-selected "+rankerName(d.selected_ranker):"Selected retrieval strategy");
    elText("history-detail",d.cold_start?"Like catalog items to personalize":"Positive history and local likes");
    elText("hero-status",d.cold_start?"New or cold-start profile":"Personalized discovery");
    elText("hero-title",d.cold_start?"Find your next favorite.":"Picks shaped by your interests.");
    elText("hero-description",d.cold_start?"Start with popular picks. Like products or select a historical shopper to unlock personalized recommendations.":"Explore ranked products based on positive history and your latest feedback.");
    elText("rec-desc",d.cold_start?"Popular picks until this profile has positive preferences.":"Ranked by relevance. Previously seen, liked and hidden products are excluded.");
    renderItems("rec-grid",d.items,true);renderPreferences(d.feedback)
  }catch(e){if(epoch===recEpoch){stopLoading("rec-grid");notice(e.message,"error")}}finally{if(epoch===recEpoch)$("refresh").disabled=false}
}
async function loadCatalog(){
  const epoch=++catEpoch,user=profileId;loadingGrid("catalog-grid");
  const params=new URLSearchParams({q:$("query").value,category:$("category").value,offset,limit});
  try{
    const [data,feedback]=await Promise.all([api("/api/catalog?"+params),api("/api/feedback/"+encodeURIComponent(user))]);
    if(epoch!==catEpoch||user!==profileId)return;
    currentFeedback=feedback;total=data.total;renderItems("catalog-grid",data.items,false);
    elText("catalog-count",count(total)+" matching products");
    elText("page-number",total?"Page "+(Math.floor(offset/limit)+1)+" of "+Math.ceil(total/limit):"No results");
    $("previous").disabled=offset===0;$("next").disabled=offset+limit>=total;
    elText("catalog-note",overview?.dataset?.source?.metadata_mode==="lean"?"Lean dataset: product photos and long descriptions are not included.":"Prices and details are from the dataset.");
  }catch(e){if(epoch===catEpoch){stopLoading("catalog-grid");notice(e.message,"error")}}
}
function metricValue(value,metric){return metric==="catalog_coverage"?pct(value,2):fmt(value,5)}
function drawBars(){
  if(!benchmark)return;
  const metric=$("metric").value,entries=Object.entries(benchmark.models).sort((a,b)=>(b[1][metric]||0)-(a[1][metric]||0)),max=Math.max(...entries.map(([,v])=>v[metric]||0),.000001),bars=$("bars");
  bars.replaceChildren();
  for(const [m,v] of entries){
    const row=node("div",undefined,"bar-row"),track=node("div",undefined,"bar-track"),fill=node("div",undefined,"bar-fill"+(v[metric]===max?" best":""));
    fill.style.width=(v[metric]||0)/max*100+"%";track.append(fill);
    row.append(node("span",names[m]),track,node("span",metricValue(v[metric],metric),"bar-value"));bars.append(row)
  }
  const best=entries[0];elText("chart-annotation",best?names[best[0]]+" leads for "+$("metric").selectedOptions[0].textContent+" on this evaluation.":"No comparable metrics available.")
}
function renderDiagnostics(b){
  const warm=b.segments?.warm?.users,cold=b.segments?.cold?.users;
  const bar=$("segment-bar"),detail=$("segment-detail");bar.replaceChildren();detail.replaceChildren();
  if(typeof warm==="number"&&typeof cold==="number"&&warm+cold>0){
    for(const [label,n,rec] of [["Warm",warm,b.candidate_recall_by_segment?.warm],["Cold-start",cold,b.candidate_recall_by_segment?.cold]]){
      const part=node("span");part.style.width=100*n/(warm+cold)+"%";part.title=label+": "+n;bar.append(part);
      const info=node("span");info.append(node("b",label+" "+pct(n/(warm+cold))),node("span",count(n)+" evaluated users"));
      if(typeof rec==="number")info.append(node("span","Candidate recall "+pct(rec,2)));detail.append(info)
    }
  }else{detail.append(node("p","Segment breakdown unavailable.","muted"))}
  const outcome=$("ranking-outcome");outcome.replaceChildren();
  for(const [label,value] of [["Selected ranker",b.models.ranked?.ndcg],["Popularity",b.models.popularity?.ndcg]]){
    const box=node("div");box.append(node("small",label+" NDCG"),node("strong",fmt(value,6)));outcome.append(box)
  }
  const delta=b.ranked_vs_popularity_ndcg?.mean_difference,interval=b.ranked_vs_popularity_ndcg?.percentile_95_ci;
  const result=typeof delta==="number"?(delta>0?"Ranker leads popularity":delta<0?"Popularity leads the selected ranker":"Ranker and popularity tie")+" by "+fmt(Math.abs(delta),6)+" NDCG.":"Ranker comparison unavailable.";
  elText("outcome-detail",rankerName(b.ranker.selected)+" was selected on validation. "+result+(Array.isArray(interval)?" Paired 95% interval: ["+fmt(interval[0],6)+", "+fmt(interval[1],6)+"].":""))
}
async function loadBenchmark(){
  try{
    benchmark=await api("/api/benchmark");const b=benchmark,d=b.dataset,synthetic=d.source.kind==="synthetic_demo";
    elText("benchmark-notice",synthetic?"Synthetic demo results — validate functionality only; not evidence of real-world performance.":(d.source.source_note||"Offline benchmark on the ingested sample")+" — offline results, not live business performance.");
    elText("eval-users",count(b.evaluated_users));elText("eval-candidate",pct(b.candidate_recall,2));elText("eval-latency",fmt(b.latency_ms_all_methods?.p95,1)+" ms");elText("eval-coverage",pct(b.catalog_target_coverage,2));
    const dl=$("dataset");dl.replaceChildren();
    for(const [label,value] of [["Source",d.source.category||d.source.kind.replaceAll("_"," ")],["Interactions",d.events],["Users",d.users],["Items",d.items],["Serving catalog",d.serving_catalog_items??d.items],["Positive events",d.positive_events],["Density",pct(d.density,4)],["Cutoff K",b.k]])dl.append(node("dt",label),node("dd",typeof value==="number"?count(value):String(value??"—")));
    const split=$("split-bar"),labels=$("split-labels");split.replaceChildren();labels.replaceChildren();
    for(const [name,n] of [["Train",b.split.train_events],["Validation",b.split.validation_events],["Test",b.split.test_events]]){const part=node("span");part.style.width=100*n/d.events+"%";part.title=name+": "+count(n);split.append(part);labels.append(node("span",name+" "+count(n)))}
    const results=$("results");results.replaceChildren();const best=Math.max(...Object.values(b.models).map(v=>v.ndcg||0));
    for(const [m,v] of Object.entries(b.models)){const tr=node("tr",undefined,v.ndcg===best?"best-row":"");tr.append(node("td",names[m]));for(const k of ["ndcg","recall","precision","map","hit_rate","catalog_coverage"])tr.append(node("td",metricValue(v[k],k)));results.append(tr)}
    const validation=b.ranker.validation_ndcg||{};
    elText("ranker-status","Selected on validation: "+rankerName(b.ranker.selected)+". "+(Object.keys(validation).length?"Validation NDCG: "+Object.entries(validation).map(([m,v])=>rankerName(m)+" "+fmt(v,5)).join(" · ")+".":"No comparable validation scores."));
    renderDiagnostics(b);drawBars()
  }catch(e){notice(e.message,"error")}
}
function describeProfile(){
  if(profileId===guest){elText("profile-detail","Your own local profile. Like products to personalize it.");return}
  const shopper=overview?.users.find(u=>u.id===profileId),signals=shopper?.positive_interactions,interests=shopper?.interests||[];
  elText("profile-detail","Historical dataset shopper"+(signals===undefined?"":" · "+signals+" positive "+(signals===1?"signal":"signals"))+(interests.length?" · Interests: "+interests.join(", "):signals===0?" · No positive history; uses popular picks.":""))
}
async function initialize(){
  loadingGrid("rec-grid");
  try{
    overview=await api("/api/overview");const d=overview.dataset;
    elText("version","Model "+overview.version);elText("data-pill",d.source.kind==="synthetic_demo"?"Synthetic demo":"Real dataset");
    elText("hero-products",count(d.serving_catalog_items??d.items));elText("hero-users",count(d.users));elText("hero-events",count(d.events));
    for(const [index,u] of overview.users.entries()){const opt=node("option","Shopper "+String(index+1).padStart(2,"0")+" · "+u.interactions+" "+(u.interactions===1?"interaction":"interactions"));opt.value=u.id;$("profile").append(opt)}
    describeProfile();for(const category of overview.categories){const opt=node("option",category);opt.value=category;$("category").append(opt)}
    if(activeTab==="discover")await loadRecs();
    else if(activeTab==="catalog")await loadCatalog();
  }catch(e){stopLoading("rec-grid");elText("data-pill","Model unavailable");notice(e.message,"error")}
}
document.querySelectorAll("[data-tab]").forEach(b=>b.onclick=()=>show(b.dataset.tab));
document.querySelectorAll("[data-go]").forEach(b=>b.onclick=()=>show(b.dataset.go));
$("profile").onchange=()=>{profileId=$("profile").value==="guest"?guest:$("profile").value;currentFeedback={liked:[],hidden:[]};describeProfile();notice("");if(activeTab==="discover")loadRecs();else if(activeTab==="catalog")loadCatalog()};
$("method").onchange=loadRecs;
$("refresh").onclick=loadRecs;
$("metric").onchange=drawBars;
$("search-form").onsubmit=e=>{e.preventDefault();offset=0;loadCatalog()};
$("category").onchange=()=>{offset=0;loadCatalog()};
$("reset-filters").onclick=()=>{$("query").value="";$("category").value="";offset=0;loadCatalog()};
$("previous").onclick=()=>{offset=Math.max(0,offset-limit);loadCatalog()};
$("next").onclick=()=>{if(offset+limit<total){offset+=limit;loadCatalog()}};
initialize();
