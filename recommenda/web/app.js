"use strict";
const $ = id => document.getElementById(id);
const names = {popularity:"Popularity",collaborative:"Collaborative",content:"Content-based",factorization:"Matrix factorization",hybrid:"Weighted hybrid",ranked:"Selected ranker"};
const symbols = {"Audio":"♫","Computing":"⌨","Photography":"◎","Smart home":"◈","Gaming":"◉","Travel tech":"↗","Office":"▤","Fitness tech":"◇"};
let overview, benchmark, profileId, offset = 0, limit = 18, total = 0, recEpoch=0, catEpoch=0;
const titles = new Map();
const sessionKey = "recommenda-local-profile";
let guest = localStorage.getItem(sessionKey);
if (!guest) {guest = "guest-" + (globalThis.crypto?.randomUUID?.() || Math.random().toString(36).slice(2)); localStorage.setItem(sessionKey, guest);}
profileId = guest;
function node(tag, text, cls){const e=document.createElement(tag); if(text!==undefined)e.textContent=text;if(cls)e.className=cls;return e;}
async function api(path, options){const r=await fetch(path, options);if(!r.ok){let detail;try{detail=(await r.json()).detail}catch{};throw Error(typeof detail==="string"?detail:"Request failed ("+r.status+")");}return r.json();}
function notice(message, kind=""){const e=$("notice");e.textContent=message;e.className="notice "+kind;e.hidden=!message;}
function fmt(value, digits=3){return typeof value==="number"?value.toFixed(digits):"—";}
function elText(id, value){$(id).textContent=value;}
function show(tab){
  const meta={discover:["Discover your next favorite.","Explore personalized picks and tune your preferences."],catalog:["Find something worth keeping.","Search the catalog and teach the system what you like."],evaluate:["Measure what matters.","Inspect held-out ranking quality, data, and model behavior."]};
  document.querySelectorAll(".page").forEach(e=>e.hidden=e.id!==tab);
  document.querySelectorAll(".nav").forEach(b=>{b.classList.toggle("active",b.dataset.tab===tab);b.setAttribute("aria-current",b.dataset.tab===tab?"page":"false")});
  elText("page-title",meta[tab][0]);elText("page-subtitle",meta[tab][1]);
  if(tab==="catalog")loadCatalog();if(tab==="discover")loadRecs();if(tab==="evaluate")loadBenchmark();
}
function productCard(item, isRec){
  titles.set(item.item_id,item.title);
  const card=node("article",undefined,"product"), visual=node("div",undefined,"product-visual");
  const glyph=node("span",symbols[item.category]||"◇","glyph");glyph.setAttribute("aria-hidden","true");visual.append(glyph);
  // Only load secure image URLs explicitly supplied by the dataset.
  try{const url=new URL(item.image_url);if(url.protocol==="https:"){const img=node("img");img.src=url.href;img.alt=item.title;img.loading="lazy";img.referrerPolicy="no-referrer";img.onerror=()=>img.remove();visual.append(img);}}catch{}
  visual.append(node("span",item.category,"category-tag"));if(isRec)visual.append(node("span","#"+item.rank,"rank-tag"));
  const body=node("div",undefined,"product-body");body.append(node("div",item.title,"product-name"),node("p",item.description||"Product details unavailable","product-desc"));
  if(item.price!==null){const currency=overview?.dataset?.source?.currency||"USD";let price;try{price=new Intl.NumberFormat("en",{style:"currency",currency}).format(item.price);}catch{price=item.price.toFixed(2);}body.append(node("div",price,"price"));}
  if(item.reason)body.append(node("div",item.reason,"reason"));
  const actions=node("div",undefined,"actions");
  for(const [action,label] of [["like","♡ Like"],["hide","Hide"]]){
    const b=node("button",label,"action "+action);b.type="button";b.addEventListener("click",async()=>{b.disabled=true;try{await setFeedback(item.item_id,action);if(!isRec){b.textContent=action==="like"?"Liked ✓":"Hidden ✓";}}finally{b.disabled=false;}});actions.append(b);
  }body.append(actions);card.append(visual,body);return card;
}
function renderItems(id, items, isRec){const grid=$(id);grid.replaceChildren(...items.map(item=>productCard(item,isRec)));if(!items.length)grid.append(node("p","No eligible products found. Try another profile or search.","muted"));}
async function setFeedback(item_id, action){
  try{const user=profileId;const feedback=await api("/api/feedback",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({user_id:user,item_id,action})});if(user!==profileId)return;renderPreferences(feedback);notice(action==="clear"?"Preference removed.":action==="like"?"Preference saved. Recommendations updated.":"Product hidden from recommendations.");if(!$("discover").hidden)await loadRecs();}catch(e){notice(e.message,"error")}
}
function renderPreferences(feedback){
  const list=$("preferences");list.replaceChildren();for(const [kind,ids] of [["Liked",feedback.liked],["Hidden",feedback.hidden]]){
    for(const item of ids){const chip=node("span",kind+": "+(titles.get(item)||item),"pref"), b=node("button","×");b.setAttribute("aria-label","Remove preference for "+(titles.get(item)||item));b.onclick=()=>setFeedback(item,"clear");chip.append(b);list.append(chip);}
  }if(!list.children.length)list.append(node("p","No local preferences yet.","muted"));
}
async function loadRecs(){
  const epoch=++recEpoch,user=profileId,method=$("method").value;try{const d=await api("/api/recommendations/"+encodeURIComponent(user)+"?k=12&method="+method);if(epoch!==recEpoch)return;
    elText("metric-model",names[d.method]);elText("metric-history",d.history_size.toLocaleString());elText("metric-latency",fmt(d.latency_ms,1)+" ms");elText("model-detail",d.cold_start?"Cold-start popularity fallback":d.method==="ranked"?"Validation-selected "+(d.selected_ranker||"ranker"):"Selected retrieval strategy");elText("history-detail",d.cold_start?"Like catalog items to personalize":"Positive history and local likes");
    elText("rec-desc",d.cold_start?"Popular picks for a new shopper. Like a product to personalize.":"Ranked by relevance. Excludes seen, liked and hidden products.");renderItems("rec-grid",d.items,true);renderPreferences(d.feedback);
  }catch(e){if(epoch===recEpoch)notice(e.message,"error")}
}
async function loadCatalog(){
  const epoch=++catEpoch;const params=new URLSearchParams({q:$("query").value,category:$("category").value,offset,limit});try{const data=await api("/api/catalog?"+params);if(epoch!==catEpoch)return;total=data.total;renderItems("catalog-grid",data.items,false);elText("catalog-count",total.toLocaleString()+" matching products");elText("page-number",total?"Page "+(Math.floor(offset/limit)+1)+" of "+Math.ceil(total/limit):"No results");$("previous").disabled=offset===0;$("next").disabled=offset+limit>=total;}catch(e){if(epoch===catEpoch)notice(e.message,"error")}
}
function drawBars(){if(!benchmark)return;const metric=$("metric").value,entries=Object.entries(benchmark.models),max=Math.max(...entries.map(([,v])=>v[metric]||0),.000001);const bars=$("bars");bars.replaceChildren();for(const [m,v] of entries){const row=node("div",undefined,"bar-row"),track=node("div",undefined,"bar-track"),fill=node("div",undefined,"bar-fill"+(v[metric]===max?" best":""));fill.style.width=(v[metric]||0)/max*100+"%";track.append(fill);row.append(node("span",names[m]),track,node("span",fmt(v[metric]),"bar-value"));bars.append(row);}}
async function loadBenchmark(){
  try{benchmark=await api("/api/benchmark");const b=benchmark,d=b.dataset,synthetic=d.source.kind==="synthetic_demo";
  elText("benchmark-notice",synthetic?"Synthetic demo results — validate functionality only; not evidence of real-world performance.":(d.source.source_note||"Offline benchmark on the ingested sample")+" · Offline results, not a live business-impact measurement.");
  elText("eval-users",b.evaluated_users.toLocaleString());elText("eval-candidate",b.candidate_recall===null?"—":(100*b.candidate_recall).toFixed(1)+"%");elText("eval-latency",fmt(b.latency_ms_all_methods.p95,1)+" ms");
  const dl=$("dataset");dl.replaceChildren();for(const [label,value] of [["Data source",d.source.kind.replaceAll("_"," ")],["Interactions",d.events],["Users",d.users],["Items",d.items],["Serving catalog",d.serving_catalog_items??d.items],["Positive events",d.positive_events],["Density",(100*d.density).toFixed(2)+"%"],["Cutoff K",b.k]]){dl.append(node("dt",label),node("dd",typeof value==="number"?value.toLocaleString():value));}
  const split=$("split-bar"),labels=$("split-labels");split.replaceChildren();labels.replaceChildren();for(const [name,n] of [["Train",b.split.train_events],["Validation",b.split.validation_events],["Test",b.split.test_events]]){const part=node("span");part.style.width=100*n/d.events+"%";split.append(part);labels.append(node("span",name+" "+n.toLocaleString()));}
  const results=$("results");results.replaceChildren();const best=Math.max(...Object.values(b.models).map(v=>v.ndcg||0));for(const [m,v] of Object.entries(b.models)){const tr=node("tr",undefined,v.ndcg===best?"best-row":"");tr.append(node("td",names[m]));for(const k of ["ndcg","recall","precision","map","hit_rate","catalog_coverage"])tr.append(node("td",fmt(v[k])));results.append(tr);}
  const selected=b.ranker.selected||"pairwise",validation=b.ranker.validation_ndcg||{};
  const warm=b.segments?.warm?.users, cold=b.segments?.cold?.users;
  const compared=b.ranked_vs_popularity_ndcg?.mean_difference;
  const comparison=typeof compared==="number" ? (" Test NDCG difference from popularity: "+(compared>0?"+":"")+fmt(compared,6)+".") : "";
  const segments=typeof warm==="number"&&typeof cold==="number" ? " Evaluated shoppers: "+warm+" warm, "+cold+" cold-start." : "";
  const recall=b.candidate_recall_by_segment;
  const recallText=recall ? " Candidate recall: warm "+(typeof recall.warm==="number"?(100*recall.warm).toFixed(1)+"%":"—")+", cold "+(typeof recall.cold==="number"?(100*recall.cold).toFixed(1)+"%":"—")+"." : "";
  elText("ranker-status","Selected on validation: "+selected+". "+(Object.keys(validation).length?"Validation NDCG: "+Object.entries(validation).map(([m,v])=>m+" "+fmt(v,5)).join(" · ")+". ":"")+"Catalog target coverage: "+(b.catalog_target_coverage===null||b.catalog_target_coverage===undefined?"—":(100*b.catalog_target_coverage).toFixed(1)+"%")+"."+segments+recallText+comparison);
  drawBars();
  }catch(e){notice(e.message,"error")}
}
async function initialize(){
  try{overview=await api("/api/overview");elText("version","Model "+overview.version);elText("data-pill",overview.dataset.source.kind==="synthetic_demo"?"Synthetic demo":"Real-data sample");
  for(const [index,u] of overview.users.entries()){
    const opt=node("option","Shopper "+String(index+1).padStart(2,"0")+" · "+u.interactions+" "+(u.interactions===1?"interaction":"interactions"));
    opt.value=u.id;$("profile").append(opt);
  }
  describeProfile();
  for(const category of overview.categories){const opt=node("option",category);opt.value=category;$("category").append(opt);}
  await loadRecs();
  }catch(e){elText("data-pill","Model unavailable");notice(e.message,"error")}
}
document.querySelectorAll("[data-tab]").forEach(b=>b.onclick=()=>show(b.dataset.tab));document.querySelectorAll("[data-go]").forEach(b=>b.onclick=()=>show(b.dataset.go));
function describeProfile(){
  if(profileId===guest){elText("profile-detail","Your own local profile. Like products to personalize it.");return;}
  const shopper=overview?.users.find(u=>u.id===profileId);
  const signals=shopper?.positive_interactions;
  const interests=shopper?.interests||[];
  elText("profile-detail", "Historical dataset shopper"+(signals===undefined?"":" · "+signals+" positive "+(signals===1?"signal":"signals"))+
    (interests.length?" · Interests: "+interests.join(", "):signals===0?" · No positive history; uses popular picks.":""));
}
$("profile").onchange=()=>{profileId=$("profile").value==="guest"?guest:$("profile").value;describeProfile();notice("");if(!$("discover").hidden)loadRecs();};
$("method").onchange=loadRecs;$("refresh").onclick=loadRecs;$("metric").onchange=drawBars;$("search-form").onsubmit=e=>{e.preventDefault();offset=0;loadCatalog()};$("category").onchange=()=>{offset=0;loadCatalog()};$("previous").onclick=()=>{offset=Math.max(0,offset-limit);loadCatalog()};$("next").onclick=()=>{if(offset+limit<total){offset+=limit;loadCatalog()}};
initialize();
