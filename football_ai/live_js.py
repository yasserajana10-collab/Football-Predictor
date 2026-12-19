"""Browser-side live engine: the board page polls the score feeds itself and re-runs the in-play
model every 30 s, so live numbers never wait for the next server/CI rebuild.

LIVE_ENGINE is a line-for-line port of live.run (same constants, same minute-by-minute dynamic
programme) plus markets.pick_score; tests/test_live_js.py checks it against the Python engine.
"""
from . import live as lv
from . import markets as mk

LIVE_ENGINE = f"""
const MB={{C:{lv.C_PROFILE},STOP:{lv.STOPPAGE},RO:{lv.RED_OWN},RP:{lv.RED_OPP},TB:{lv.TRAIL_BOOST},LD:{lv.LEAD_DAMP},
 PRIOR:{lv.PRIOR_STRENGTH},XS:{lv.XG_PER_SHOT},XT:{lv.XG_PER_SOT},MAXG:{mk.MAX_GOALS},MARGIN:{mk.PICK_MARGIN}}};
MB.g=t=>1+MB.C*Math.min(t,90)/90;
MB.Z=(()=>{{let z=0;for(let t=0;t<90;t++)z+=MB.g(t+.5);return z+MB.STOP*MB.g(90);}})();
MB.expo=(a,b)=>{{let s=0,t=a;while(t<b-1e-9){{const st=Math.min(1,b-t);s+=MB.g(t+st/2)*st;t+=st;}}return s/MB.Z;}};
MB.obsXg=(shots,sot)=>{{if(shots==null&&sot==null)return null;sot=sot||0;const off=Math.max((shots??sot)-sot,0);
 return off*MB.XS+sot*MB.XT;}};
MB.form=(pre,obs,minute)=>(obs==null||minute<=0)?1:(MB.PRIOR+obs)/(MB.PRIOR+pre*MB.expo(0,minute));
MB.run=(lam,mu,s)=>{{
 const n=MB.MAXG+1,end=90+MB.STOP;
 const fh=MB.form(lam,MB.obsXg(s.hs,s.hsot),s.minute),fa=MB.form(mu,MB.obsXg(s.as,s.asot),s.minute);
 const bh=lam*fh*MB.RO**s.hr*MB.RP**s.ar/MB.Z,ba=mu*fa*MB.RO**s.ar*MB.RP**s.hr/MB.Z;
 let p=Array.from({{length:n}},()=>new Float64Array(n));
 const h0=Math.min(s.hg,MB.MAXG),a0=Math.min(s.ag,MB.MAXG);p[h0][a0]=1;
 let nh=0,na=0,none=1,t=s.minute;
 while(t<end-1e-9){{
  const st=Math.min(1,end-t),g=MB.g(t+st/2)*st,w=.4+.6*Math.min(t,90)/90;
  const q=Array.from({{length:n}},()=>new Float64Array(n));let tot=0;
  for(let i=0;i<n;i++)for(let j=0;j<n;j++){{
   const d=i-j,sh=d<0?1+MB.TB*w:d>0?1-MB.LD*w:1,sa=d>0?1+MB.TB*w:d<0?1-MB.LD*w:1;
   const ph=1-Math.exp(-bh*g*sh),pa=1-Math.exp(-ba*g*sa);
   if(i===h0&&j===a0){{nh+=none*ph*(1-pa/2);na+=none*pa*(1-ph/2);none*=(1-ph)*(1-pa);}}
   const v=p[i][j];if(!v)continue;
   q[i][j]+=v*(1-ph)*(1-pa);
   if(i+1<n)q[i+1][j]+=v*ph*(1-pa);
   if(j+1<n)q[i][j+1]+=v*pa*(1-ph);
   if(i+1<n&&j+1<n)q[i+1][j+1]+=v*ph*pa;
  }}
  for(const r of q)for(const v of r)tot+=v;
  for(const r of q)for(let j=0;j<n;j++)r[j]/=tot;
  p=q;t+=st;
 }}
 const res={{home:0,draw:0,away:0}};let best=null,mode=null;
 for(let i=0;i<n;i++)for(let j=0;j<n;j++){{const v=p[i][j];res[i>j?'home':i<j?'away':'draw']+=v;
  if(!mode||v>mode[1])mode=[i+'-'+j,v];}}
 const o=Object.keys(res).reduce((a,b)=>res[a]>=res[b]?a:b);
 const any=o!=='draw'&&res[o]-res.draw<=MB.MARGIN;
 for(let i=0;i<n;i++)for(let j=0;j<n;j++){{
  const ok=any||(o==='home'?i>j:o==='away'?i<j:i===j);if(ok&&(!best||p[i][j]>best[1]))best=[i+'-'+j,p[i][j]];}}
 const flat=[];for(let i=0;i<n;i++)for(let j=0;j<n;j++)flat.push([i+'-'+j,p[i][j]]);flat.sort((a,b)=>b[1]-a[1]);
 const over={{}};for(const L of [0.5,1.5,2.5,3.5,4.5]){{let s2=0;for(let i=0;i<n;i++)for(let j=0;j<n;j++)if(i+j>L)s2+=p[i][j];over[L.toFixed(1)]=s2;}}
 const g10=1-Math.exp(-(bh+ba)*MB.Z*MB.expo(s.minute,Math.min(s.minute+10,end)));
 return {{result:res,pick:best,top:flat.slice(0,4),next:{{home:nh,away:na,none}},g10,over,p,rate:{{h:bh,a:ba}},end}};
}};
"""

# Score-feed parsers shared by the board and the match agent (ESPN public scoreboard, TheSportsDB).
FEED_JS = """
function espnMinute(st){const ty=st.type||{};if(ty.state==='pre')return 0;if((ty.name||'').includes('HALFTIME'))return 45;
 if(ty.state==='post')return 95;const n=(st.displayClock||'').match(/\\d+/g);if(n)return n.slice(0,2).reduce((a,b)=>a+ +b,0);
 return st.clock?st.clock/60:0;}
function parseEspn(ev){const c=ev.competitions[0],st=c.status||ev.status||{},ty=st.type||{};
 const side={};for(const t of c.competitors){const s={};for(const x of t.statistics||[])s[x.name]=parseFloat(x.displayValue);
  side[t.homeAway]={id:t.team&&t.team.id,goals:parseInt(t.score||0),shots:s.totalShots,sot:s.shotsOnTarget,
   corners:s.wonCorners,poss:s.possessionPct,reds:0};}
 const tl=[];
 for(const d of c.details||[]){const k=['home','away'].find(k=>side[k].id===(d.team||{}).id);if(!k)continue;
  if(d.redCard)side[k].reds++;
  const who=((d.athletesInvolved||[])[0]||{}).displayName||'';
  tl.push({min:(d.clock||{}).displayValue||'',side:k,who,goal:!!d.scoringPlay,red:!!d.redCard,yellow:!!d.yellowCard,
   pen:!!d.penaltyKick,og:!!d.ownGoal});}
 const off=/POSTPONED|CANCEL|ABANDON|SUSPEND/.test(ty.name||'');
 return {id:String(ev.id),state:off?'off':ty.state,status:ty.shortDetail||ty.description||'',minute:espnMinute(st),
  hg:side.home.goals,ag:side.away.goals,hs:side.home.shots,as:side.away.shots,hsot:side.home.sot,asot:side.away.sot,
  hr:side.home.reds,ar:side.away.reds,hc:side.home.corners,ac:side.away.corners,hp:side.home.poss,ap:side.away.poss,tl};}
// ESPN match summary: lineups with in-game player stats (goals, assists, shots, cards) and who is on the pitch.
function posOf(ab){ab=(ab||'').toUpperCase();if(ab==='G'||ab==='GK')return 'G';if(ab==='DM')return 'M';
 if(/^(CD|CB|LB|RB|LWB|RWB|D)/.test(ab))return 'D';if(/^(AM|LM|RM)/.test(ab))return 'AM';
 if(/^(F|CF|ST|LW|RW|LF|RF|S)/.test(ab))return 'F';return 'M';}
function parseSummary(j){const out=[];
 for(const t of j.rosters||[]){const side=t.homeAway;if(side!=='home'&&side!=='away')continue;
  const ab={},nm=p=>(p.athlete||{}).displayName||'';
  for(const p of t.roster||[])ab[nm(p)]=p;
  const role=(p,d=0)=>{const a=(p.position||{}).abbreviation;  // a substitute plays the role of the man he replaced
   if(a&&a!=='SUB')return a;const f=p.subbedInFor&&ab[((p.subbedInFor||{}).athlete||{}).displayName];return f&&d<5?role(f,d+1):'M';};
  for(const p of t.roster||[]){const s={};for(const x of p.stats||[])s[x.name]=+x.value||0;
   const on=!!(((p.starter&&!p.subbedOut)||(p.subbedIn&&!p.subbedOut))&&!s.redCards);
   const subAt=((p.plays||[]).find(x=>x.substitution)||{clock:{}}).clock.displayValue||'';
   out.push({name:nm(p),short:(p.athlete||{}).shortName||'',side,pos:posOf(role(p)),subAt,
    on,starter:!!p.starter,subIn:!!p.subbedIn,subOut:!!p.subbedOut,goals:s.totalGoals||0,assists:s.goalAssists||0,
    shots:s.totalShots||0,sot:s.shotsOnTarget||0,fouls:s.foulsCommitted||0,yellow:s.yellowCards||0,red:s.redCards||0});}}
 return out;}
function parseTsdb(e){const s=e.strStatus||'NS',live={'1H':1,'HT':1,'2H':1,'ET':1,'LIVE':1}[s];
 const ko=new Date((e.strTimestamp||(e.dateEvent+'T'+(e.strTime||'00:00:00')))+(/Z|\\+/.test(e.strTimestamp||'')?'':'Z'));
 const el=(Date.now()-ko)/60000;const minute=s==='HT'?45:s==='1H'?Math.min(45,el):Math.min(90,Math.max(46,el-15));
 return {id:'tsdb:'+e.idEvent,state:live?'in':(['FT','AET','PEN'].includes(s)?'post':'pre'),status:live?(s==='HT'?'HT':Math.round(minute)+"'"):s,
  minute:live?minute:0,hg:+(e.intHomeScore||0),ag:+(e.intAwayScore||0),hr:0,ar:0};}
"""

# Feed polling + DOM updates for the board page.
BOARD_LIVE = """
const LD=JSON.parse(document.getElementById('live-data').textContent);
const pc=(p,d=0)=>(100*p).toFixed(d)+'%';
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function bar3(r,h,a){return `<div class='bar3'><div style='flex:${r.home.toFixed(4)};background:var(--home)'></div>`+
 `<div style='flex:${r.draw.toFixed(4)};background:var(--draw)'></div><div style='flex:${r.away.toFixed(4)};background:var(--away)'></div></div>`+
 `<div class='l3'><span><b>${pc(r.home)}</b> home</span><span><b>${pc(r.draw)}</b> draw</span><span><b>${pc(r.away)}</b> away</span></div>`;}
async function fetchAll(){
 const ymd=new Date().toISOString().slice(0,10).replace(/-/g,''),out=[];
 const codes=[...new Set(Object.values(LD).map(m=>m.src))];
 await Promise.all(codes.map(async src=>{try{
  if(src==='tsdb'){for(const ep of ['eventspastleague','eventsnextleague']){
    const r=await fetch(`https://www.thesportsdb.com/api/v1/json/123/${ep}.php?id=4520`);const j=await r.json();
    for(const e of j.events||[])out.push(parseTsdb(e));}}
  else{const r=await fetch(`https://site.api.espn.com/apis/site/v2/sports/soccer/${src}/scoreboard?dates=${ymd}`);
    const j=await r.json();for(const ev of j.events||[])out.push(parseEspn(ev));}
 }catch(e){}}));
 return out;}
function paint(f){
 const m=LD[f.id];if(!m)return;
 const card=document.querySelector(`[data-id="${CSS.escape(f.id)}"]`);if(!card)return;
 const live=f.state==='in',fin=f.state==='post';
 const r=live?MB.run(m.lam,m.mu,f):null;
 if(fin){settle(card,f,m);return;}
 if(card.classList.contains('card')){
  card.querySelector('.js-score').textContent=`${f.hg}–${f.ag}`;
  card.querySelector('.js-min').textContent='● '+(fin?'FT':f.status||Math.round(f.minute)+"'");
  if(!r)return;
  card.querySelector('.js-bar').innerHTML=bar3(r.result,m.home,m.away);
  card.querySelector('.js-ng').innerHTML=`<span style="color:var(--home)">●</span> ${pc(r.next.home)} · <span style="color:var(--away)">●</span> ${pc(r.next.away)}`;
  card.querySelector('.js-g10').textContent=pc(r.g10);
  const L=Object.keys(r.over).find(k=>+k>f.hg+f.ag);const ov=card.querySelector('.js-over');
  if(ov)ov.innerHTML=L?`<small>Over ${L}</small><b>${pc(r.over[L])}</b>`:'';
  card.querySelector('.js-pred').innerHTML=`Predicted final: <b>${r.pick[0]}</b> ${pc(r.pick[1])} · then `+
   r.top.filter(x=>x[0]!==r.pick[0]).slice(0,2).map(x=>`${x[0]} ${pc(x[1])}`).join(' · ');
 }else{ // upcoming row that has kicked off
  const tag=card.querySelector('.js-live');
  if(live||fin){tag.innerHTML=`<b style="color:var(--live)">${fin?'FT':'● '+(f.status||Math.round(f.minute)+"'")} ${f.hg}–${f.ag}</b>`+
   (r?` · predicted final <b>${r.pick[0]}</b>`:'');}
  if(r)card.querySelector('.js-bar').innerHTML=bar3(r.result,m.home,m.away);
 }}
// Full time: the match is decided, so the bars become the actual result and the card grades the brain's call.
function settle(card,f,m){
 const o=f.hg>f.ag?'home':f.hg===f.ag?'draw':'away',sc=f.hg+'-'+f.ag,one={home:0,draw:0,away:0};one[o]=1;
 const NAME={home:m.home+' win',draw:'Draw',away:m.away+' win'};
 const tick=ok=>ok?'<b style="color:#2f9e44">✓</b>':'<b style="color:var(--live)">✗</b>';
 const verdict=(m.pick?`Brain called <b>${esc(NAME[m.pick])}</b> ${tick(m.pick===o)}`:'')+
  (m.score?` · predicted score <b>${esc(m.score)}</b> ${tick(m.score===sc)}`:'');
 if(card.classList.contains('card')){
  card.classList.add('done');
  card.querySelector('.js-score').textContent=`${f.hg}–${f.ag}`;
  card.querySelector('.js-min').textContent='FT';
  card.querySelector('.js-bar').innerHTML=bar3(one,m.home,m.away);
  card.querySelector('.js-ng').textContent='Match over';
  card.querySelector('.js-g10').textContent='—';
  const ov=card.querySelector('.js-over');if(ov)ov.innerHTML=`<small>Total goals</small><b>${f.hg+f.ag}</b>`;
  card.querySelector('.js-pred').innerHTML=`Final <b>${f.hg}–${f.ag}</b>`+(verdict?' · '+verdict:'');
 }else{
  const tag=card.querySelector('.js-live');
  tag.innerHTML=`<b style="color:var(--live)">FT ${f.hg}–${f.ag}</b>`+(verdict?' · '+verdict:'');
 }}
function recount(){const el=document.querySelector('#livecount');
 if(el)el.textContent=document.querySelectorAll('.livegrid .card:not(.done)').length;}
async function tick(){const fs=await fetchAll();fs.forEach(paint);recount();
 const el=document.querySelector('#livestamp');if(el&&fs.length)el.textContent='live scores '+new Date().toLocaleTimeString([], {hour:'2-digit',minute:'2-digit',second:'2-digit'});}
if(Object.keys(LD).length){tick();setInterval(()=>{if(!document.hidden)tick();},30000);}
"""
