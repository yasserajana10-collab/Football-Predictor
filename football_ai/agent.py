"""Match agent: a chat panel on every match page that answers questions about that one game.

It runs entirely in the browser (no API key, no server): it polls the same public score feed as the
board, keeps the live state (minute, score, shots, cards, goal timeline) and answers each question by
re-running the brain's in-play engine (LIVE_ENGINE) on the current state, or on a "what if" state.
The question parser is a small intent matcher (AGENT_JS); tests/test_agent.py drives it under node.
"""
from __future__ import annotations

import json

from .feeds import ESPN_CODES
from .live_js import FEED_JS, LIVE_ENGINE

# Pure logic: MBA.answer(question, state, data) -> {text, chips}. No DOM, so node can test it.
AGENT_LOGIC = r"""
const MBA={};
MBA.pc=(p)=>{const v=100*p;return (v>0&&v<0.5?'&lt;1':v>99.5&&v<100?'&gt;99':v.toFixed(0))+'%';};
MBA.esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
MBA.fold=s=>String(s).toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g,'').replace(/[’']/g,"'");
MBA.STOP=new Set(['fc','cf','afc','sc','ac','as','club','de','del','la','le','the','and','calcio','fk','sk','cd','ud','rc',
 'sv','vfb','vfl','tsg','bsc','sl','1907','1909','1910','1913','balompie','futbol','football','city','united','real','sporting','olympique']);
MBA.tokens=name=>MBA.fold(name).split(/[^a-z0-9]+/).filter(w=>w.length>=3&&!MBA.STOP.has(w));
MBA.side=(q,D)=>{const f=' '+MBA.fold(q)+' ';
 const hit=k=>MBA.tokens(D[k]).filter(w=>f.includes(w)).length+(f.includes(' '+MBA.fold(D[k])+' ')?3:0);
 let h=hit('home'),a=hit('away');
 if(/\bhome( side| team)?\b|\bhosts\b/.test(f))h+=2;if(/\baway( side| team)?\b|\bvisitors\b|\bguests\b/.test(f))a+=2;
 return h>a?'home':a>h?'away':null;};
MBA.other=s=>s==='home'?'away':'home';
MBA.run=(D,S)=>MB.run(D.lam,D.mu,S);
MBA.expTotal=R=>R.p.reduce((s,r,i)=>s+r.reduce((t,v,j)=>t+v*(i+j),0),0);
MBA.sum=(R,fn)=>{let s=0;const p=R.p;for(let i=0;i<p.length;i++)for(let j=0;j<p.length;j++)if(fn(i,j))s+=p[i][j];return s;};
MBA.goalWithin=(R,S,a,b)=>{a=Math.max(a,S.minute);b=Math.min(b,R.end);if(b<=a)return 0;
 return 1-Math.exp(-(R.rate.h+R.rate.a)*MB.Z*MB.expo(a,b));};
MBA.remShare=(S,R)=>MB.expo(Math.min(S.minute,R.end),R.end);
MBA.clock=S=>S.state==='post'?'full time':S.state==='pre'||S.state==='off'?'before kick-off':
 (S.status&&/half/i.test(S.status)?'half-time':Math.round(S.minute)+"'");
MBA.scoreLine=(D,S)=>`${D.home} ${S.hg}–${S.ag} ${D.away}`;
MBA.leader=S=>S.hg>S.ag?'home':S.ag>S.hg?'away':null;
// One line on why the numbers look the way they do.
MBA.why=(D,S)=>{const bits=[];
 if(S.state==='pre')return `Pre-match the brain rates it ${MBA.pc(D.pre.home)} / ${MBA.pc(D.pre.draw)} / ${MBA.pc(D.pre.away)} (expected goals ${D.lam.toFixed(2)} v ${D.mu.toFixed(2)}).`;
 const L=MBA.leader(S);
 bits.push(L?`${D[L]} lead ${Math.max(S.hg,S.ag)}–${Math.min(S.hg,S.ag)} at ${MBA.clock(S)}`:`it's level at ${MBA.clock(S)}`);
 if(S.hs!=null&&S.as!=null){const hx=MB.obsXg(S.hs,S.hsot),ax=MB.obsXg(S.as,S.asot);
  bits.push(`shots ${S.hs}–${S.as} (on target ${S.hsot??'?'}–${S.asot??'?'})`);
  if(Math.abs(hx-ax)>0.4)bits.push(`${D[hx>ax?'home':'away']} are creating more`);}
 if(S.hr||S.ar)bits.push([S.hr?`${D.home} down to ${11-S.hr}`:'',S.ar?`${D.away} down to ${11-S.ar}`:''].filter(Boolean).join(', '));
 if(L&&S.minute>=60)bits.push(`leaders usually sit deeper late on, trailers push`);
 return bits.join(' · ')+'.';};
MBA.chips=(D,S)=>{const L=MBA.leader(S),T=L?MBA.other(L):null;
 if(S.state==='post')return ['What happened?','Did the brain call it?'];
 const c=['Who wins?','Next goal?','Goal in the next 10 min?','Over 2.5?','Both teams to score?','Final score?'];
 if(T)c.splice(1,0,`Can ${D[T]} come back?`);
 c.push(`What if ${D[T||'away']} score now?`,'Red card chance?');return c;};
MBA.help=(D)=>`Ask me anything about <b>${MBA.esc(D.home)} v ${MBA.esc(D.away)}</b>. For example: who wins, next goal, `+
 `goal in the next 15 min, goal before half-time, over/under 2.5, both teams to score, "2-1?", final score, `+
 `can ${MBA.esc(D.away)} come back, will ${MBA.esc(D.home)} keep a clean sheet, how many goals, red card / penalty / corners, `+
 `"what if ${MBA.esc(D.home)} score now?" or "what if ${MBA.esc(D.away)} get a red card?". I re-run the brain on the live state for every answer.`;

// Time window named in a question, or null: "next 15 min", "final 10mn", "last ten", "before half-time", "late".
MBA.window=(f,S,R)=>{const W='(?:\'|m\\b|mn|mns|min|mins|minute|minutes)';
 let m=f.match(new RegExp('(?:final|last|closing)\\s*(\\d+)\\s*'+W+'?'));
 if(m)return [Math.max(S.minute,R.end-+m[1]),R.end,`in the last ${m[1]} minutes`];
 m=f.match(new RegExp('(?:next|within|in the next|in)\\s*(\\d+)\\s*'+W))||f.match(new RegExp('\\b(\\d+)\\s*'+W));
 if(m)return [S.minute,S.minute+ +m[1],`in the next ${m[1]} minutes`];
 if(/last (ten|five) min/.test(f)){const n=/ten/.test(f)?10:5;return [Math.max(S.minute,R.end-n),R.end,`in the last ${n} minutes`];}
 if(/before (half|ht|the break|halftime|the half)|first half/.test(f))return [S.minute,Math.min(47,R.end),'before half-time'];
 if(/late goal|after (the )?80|stoppage|injury time|added time/.test(f))return [Math.max(S.minute,80),R.end,'from the 80th minute on'];
 if(/second half/.test(f))return [Math.max(S.minute,45),R.end,'in the second half'];
 return null;};
// Players: find one named in the question (full name, surname or one-word name like "Pedri").
MBA.player=(f,S)=>{const ps=S.players||[];let best=null,score=0,tie=false;
 for(const p of ps){const toks=MBA.fold(p.name).split(/[^a-z]+/).filter(w=>w.length>=3);
  let sc=f.includes(MBA.fold(p.name))?10:0;for(const w of toks)if(new RegExp('\\b'+w+'\\b').test(f))sc+=w===toks[toks.length-1]?3:2;
  if(sc&&p.on)sc+=0.5;                       // same name twice: the one on the pitch
  if(sc>score){score=sc;best=p;tie=false;}else if(sc&&sc===score)tie=true;}
 return score>=3||(score>=2&&!tie)?best:null;};  // surname, or a first name only one player has
// Share of a team's goals / assists a player accounts for: position prior, lifted by how involved he is today.
MBA.POS_GOAL={F:0.28,AM:0.16,M:0.09,D:0.05,G:0};MBA.POS_AST={F:0.15,AM:0.20,M:0.14,D:0.08,G:0.01};
MBA.shares=(S,side,kind)=>{const ps=(S.players||[]).filter(p=>p.side===side&&p.on);
 const team=ps.reduce((s,p)=>s+p.shots,0);const P=kind==='goal'?MBA.POS_GOAL:MBA.POS_AST;
 const w=new Map(ps.map(p=>[p,P[p.pos]*(1+(kind==='goal'?1.5*p.shots/(team+4):0.8*p.shots/(team+4)))]));
 const tot=[...w.values()].reduce((a,b)=>a+b,0)||1,keep=kind==='goal'?0.95:0.75; // ~5% own goals; ~75% of goals have an assist
 return new Map([...w].map(([p,v])=>[p,keep*v/tot]));};
MBA.sideXg=(R,S,side,a,b)=>{if(b<=a)return 0;return (side==='home'?R.rate.h:R.rate.a)*MB.Z*MB.expo(a,b);};
MBA.playerAnswer=(f,S,D,R,p)=>{const E=MBA.esc,pc=MBA.pc,team=D[p.side],nm=E(p.name);
 const today=[p.goals?`${p.goals} goal${p.goals>1?'s':''}`:'',p.assists?`${p.assists} assist${p.assists>1?'s':''}`:'',
  `${p.shots} shot${p.shots===1?'':'s'} (${p.sot} on target)`,p.yellow?'booked':'',p.red?'sent off':''].filter(Boolean).join(', ');
 const role={F:'forward',AM:'attacking midfielder',M:'midfielder',D:'defender',G:'goalkeeper'}[p.pos];
 if(!p.on){const why=p.red?'was sent off':p.subOut?'has been substituted off':'is on the bench';
  return `${nm} (${E(team)}) ${why}${p.subOut&&p.subAt?' ('+E(p.subAt)+')':''}, so nothing more from him today${p.subOut||p.red?'. Today: '+today:''}.`;}
 const win=MBA.window(f,S,R)||[S.minute,R.end,'before the final whistle'];
 if(win[1]<=win[0])return `That window has passed (${MBA.clock(S)}).`;
 const xg=MBA.sideXg(R,S,p.side,win[0],win[1]);
 const head=`${nm}, ${E(team)} ${role}${p.subIn?` (on${p.subAt?' since '+E(p.subAt):' from the bench'})`:''}. Today: ${today}.`;
 if(/booked|yellow|card|sent off|red/.test(f)){
  const r=MBA.remShare(S,R)*(win[1]-win[0])/Math.max(1,R.end-S.minute),y=(D.inc&&D.inc.yellows||4.5)/22*(1+0.35*p.fouls)*r;
  return `${head}<br>Chance he's booked ${win[2]}: <b>${pc(p.yellow?0:1-Math.exp(-y))}</b>`+(p.yellow?' (already on a yellow: a second would be a red, about '+pc(1-Math.exp(-y*0.8))+')':'')+
   `. Based on his ${p.fouls} foul${p.fouls===1?'':'s'} so far and the league card rate, so it's rough.`;}
 const g=MBA.shares(S,p.side,'goal').get(p)||0,a=MBA.shares(S,p.side,'assist').get(p)||0;
 const pg=1-Math.exp(-xg*g),pa=1-Math.exp(-xg*a),pany=1-Math.exp(-xg*(g+a));
 const ask=/assist|set up|create|provide/.test(f)?'assist':/score|goal|net|brace|hat|bag/.test(f)?'goal':'any';
 const main=ask==='assist'?`Chance ${nm} assists a goal ${win[2]}: <b>${pc(pa)}</b>`:
  ask==='goal'?`Chance ${nm} scores ${win[2]}: <b>${pc(pg)}</b>`:`Chance ${nm} scores or assists ${win[2]}: <b>${pc(pany)}</b>`;
 return `${head}<br>${main}. (Scores: ${pc(pg)} · assists: ${pc(pa)} · either: ${pc(pany)}.)<br>`+
  `How: ${E(team)} are expected to score <b>${xg.toFixed(2)}</b> goals in that window (live model, ${S.hg}–${S.ag}${S.hr||S.ar?', red cards included':''}); `+
  `${/^[aeiou]/.test(role)?'an':'a'} ${role} on the pitch is involved in about ${pc(ask==='assist'?a:g)} of his team's goals, adjusted for his shots today.`;};
// A name in the question that is neither a team nor a player in today's lineups ("will yamal score?").
MBA.COMMON=new Set('a an the to in on of for and or but if is are be will would can could should do does did you your me my we he him his they them it its this that what which who whose when where why how there their one two three goal goals score scores scored scoring assist assists assisted booked yellow red card cards sub subbed win wins draw lose next first last final late early half time minute minutes min mins mn more less over under both team teams game match chance chances odds bet now still again any get gets got make makes reckon think think? say tell give show predict prediction probability likely real fc cf club come back comeback clean sheet nil penalty pen var corner corners shot shots shoot net brace hat trick header free kick from here end whistle before after during around about with without against vs v so just also only very really much many some no yes ok okay lol bro mate'.split(' '));
MBA.unknownName=(q,f,S,D)=>{if(!(S.players||[]).length)return null;
 const team=new Set([...MBA.tokens(D.home),...MBA.tokens(D.away),...MBA.fold(D.home+' '+D.away).split(/[^a-z]+/)]);
 const known=new Set((S.players||[]).flatMap(p=>MBA.fold(p.name).split(/[^a-z]+/)));
 const cand=[];
 for(const m of q.matchAll(/(?:^|\s)([A-ZÀ-Ý][a-zà-ÿ'’-]{2,})/g))cand.push(m[1]);           // Capitalised words
 const m2=f.match(/\b(?:will|can|does|reckon|think)\s+([a-z'’-]{3,})\s+(?:to\s+)?(?:score|assist|get|bag|net|find)/)
  ||f.match(/\b([a-z'’-]{3,})\s+(?:to\s+)?(?:score|scores|assist|assists|goal)\b/);
 if(m2)cand.push(m2[1]);
 for(const c of cand){const w=MBA.fold(c).replace(/[^a-z]/g,'');
  if(w.length>=3&&!MBA.COMMON.has(w)&&!team.has(w)&&!known.has(w))return c;}
 return null;};
MBA.namedSomeone=(f,S)=>/\b(assist|booked|yellow|sub|subbed|header|brace|hat.?trick)\b/.test(f)||/\bwill [a-z]+ (score|assist)\b/.test(f);
MBA.answer=(q,S,D)=>{
 const f=MBA.fold(q).trim(),E=MBA.esc,pc=MBA.pc,N={home:E(D.home),away:E(D.away)};
 const out=t=>({text:t,chips:MBA.chips(D,S)});
 if(!f||/^(help|\?|hi|hey|hello|yo|what can you|how does this work)/.test(f))return out(MBA.help(D));
 const side=MBA.side(f,D);
 // ---- what if: re-run on an imagined state
 if(/\bif\b/.test(f)&&/(scor|goal|net|red|sent off|send off|ten men|10 men|equali)/.test(f)){
  const s=side||MBA.other(MBA.leader(S)||'home'),T={...S};
  if(T.state==='pre'||T.state==='off'){T.state='in';T.minute=Math.max(T.minute,1);}
  let what;
  if(/red|sent off|send off|ten men|10 men/.test(f)){T[s==='home'?'hr':'ar']++;what=`${N[s]} go down to ${11-T[s==='home'?'hr':'ar']} men`;}
  else{const k=s==='home'?'hg':'ag';const m=f.match(/(\d)\s*(more|goals)/);T[k]+=m?+m[1]:1;what=`${N[s]} score${m&&+m[1]>1?' '+m[1]+' more':''}`;}
  const A=MBA.run(D,S),B=MBA.run(D,T),r=x=>`${pc(x.result.home)} / ${pc(x.result.draw)} / ${pc(x.result.away)}`;
  return out(`If ${what} at ${MBA.clock(T)} (${E(D.home)} ${T.hg}–${T.ag} ${E(D.away)}):<br>`+
   `win / draw / win goes from <b>${r(A)}</b> to <b>${r(B)}</b>.<br>Most likely final then: <b>${B.pick[0]}</b> (${pc(B.pick[1])}).`);}
 if(S.state==='off')return out(`This match isn't being played right now (${E(S.status||'postponed')}). The pre-match view was ${pc(D.pre.home)} / ${pc(D.pre.draw)} / ${pc(D.pre.away)}.`);
 const R=MBA.run(D,S),res=R.result,fin=S.state==='post';
 const who=MBA.player(f,S),ghost=who?null:MBA.unknownName(q,f,S,D);
 if(ghost)return out(`I can't find <b>${E(ghost)}</b> in today's lineups for ${N.home} v ${N.away}: not in the squad, or spelled differently by ESPN. `+
  `Ask about someone on the pitch, or the <a href="${E(D.analyst||'#')}" target="_blank" rel="noopener">🧠 Claude analyst ↗</a> for a researched take.`);
 if(who&&!fin&&S.state==='in')return out(MBA.playerAnswer(f,S,D,R,who));
 if(who&&fin)return out(`It's over. ${E(who.name)} finished with ${who.goals} goal(s) and ${who.assists} assist(s), ${who.shots} shot(s).`);
 // ---- what's going on / timeline
 if(/(what.?s (happening|going on)|what happened|summary|status|update|stats|how.?s the game|how is the game|current score|what.?s the score|what is the score|timeline|who scored|scorers so far|cards so far|so far)/.test(f)){
  const tl=(S.tl||[]).filter(e=>e.goal||e.red).map(e=>`${e.goal?'⚽':'🟥'} ${E(e.min)} ${E(e.who||D[e.side])}${e.pen?' (pen)':''}${e.og?' (og)':''}`).join(' · ');
  const st=S.hs!=null?`<br>Shots ${S.hs}–${S.as}, on target ${S.hsot??'?'}–${S.asot??'?'}`+(S.hc!=null?`, corners ${S.hc}–${S.ac}`:'')+(S.hp!=null?`, possession ${Math.round(S.hp)}–${Math.round(S.ap)}%`:''):'';
  const call=D.pick?`<br>Before kick-off the brain called <b>${D.pick==='draw'?'a draw':N[D.pick]+' to win'}</b>`+(D.score?`, predicted ${E(D.score)}`:'')+'.':'';
  if(S.state==='pre')return out(`Not started yet. ${MBA.why(D,S)}${call}`);
  return out(`<b>${E(MBA.scoreLine(D,S))}</b>, ${MBA.clock(S)}.${tl?'<br>'+tl:''}${st}`+
   (fin?call:`<br>Right now: <b>${pc(res.home)}</b> ${N.home} · <b>${pc(res.draw)}</b> draw · <b>${pc(res.away)}</b> ${N.away}.`));}
 if(fin){const o=S.hg>S.ag?'home':S.hg<S.ag?'away':'draw';
  const ok=D.pick?(D.pick===o?'✓ it called the result':'✗ it missed the result'):'';
  const ex=D.score?(D.score===`${S.hg}-${S.ag}`?' and ✓ nailed the exact score':`; it predicted ${E(D.score)}`):'';
  return out(`It's over: <b>${E(MBA.scoreLine(D,S))}</b>. ${ok}${ex}. Ask "what happened?" for the timeline.`);}
 // ---- comeback / equaliser
 if(/come ?back|turn (it|this|the game) around|equali[sz]|level(l)?er|get back|rescue|recover|overturn/.test(f)){
  const L=MBA.leader(S);
  if(!L){const s=side||'home';return out(`It's level, so no comeback needed yet. ${N[s]} win from here: <b>${pc(res[s])}</b>; draw <b>${pc(res.draw)}</b>.`);}
  const T=side&&side!==L?side:MBA.other(L),k=T==='home'?(i,j)=>i>=j:(i,j)=>j>=i,need=Math.abs(S.hg-S.ag);
  return out(`${N[T]} trail by ${need}. Chance they at least draw: <b>${pc(MBA.sum(R,k))}</b>; chance they win: <b>${pc(res[T])}</b>.<br>${MBA.why(D,S)}`);}
 // ---- exact score asked as numbers
 const sc=f.match(/(\d+)\s*[-:–]\s*(\d+)/);
 if(sc){let a=+sc[1],b=+sc[2];
  if(side==='away'&&!/\b(home|away)\b/.test(f)&&a>=b&&!f.includes(MBA.fold(D.home)))[a,b]=[b,a]; // "Como win 2-1" -> 1-2
  const p=(R.p[a]||[])[b]||0;
  if(a<S.hg||b<S.ag)return out(`${a}-${b} is already gone: it's ${S.hg}-${S.ag}.`);
  return out(`Final score <b>${E(D.home)} ${a}–${b} ${E(D.away)}</b>: <b>${pc(p)}</b>. The most likely final is <b>${R.pick[0]}</b> (${pc(R.pick[1])}); `+
   `top 4: ${R.top.map(x=>x[0]+' '+pc(x[1])).join(', ')}.`);}
 if(/(correct|exact|final|end|full.?time) ?score|scoreline|how (does|will) (it|this|the game) (end|finish)|predict(ion)?\b|final result/.test(f)&&!/goal/.test(f))
  return out(`Predicted final: <b>${E(D.home)} ${R.pick[0].replace('-','–')} ${E(D.away)}</b> (${pc(R.pick[1])}). Then ${R.top.filter(x=>x[0]!==R.pick[0]).slice(0,3).map(x=>x[0]+' '+pc(x[1])).join(', ')}.<br>${MBA.why(D,S)}`);
 // ---- next goal / first goal
 if(/next goal|score next|scores next|next to score|first goal|score first|scores first|first to score|who scores/.test(f)){
  if(/first/.test(f)&&S.hg+S.ag>0){const g=(S.tl||[]).find(e=>e.goal);
   return out(`The first goal's already in${g?`: ${E(g.who||D[g.side])} (${E(D[g.side])}) ${E(g.min)}`:''}. Next goal: ${N.home} <b>${pc(R.next.home)}</b> · ${N.away} <b>${pc(R.next.away)}</b> · no more goals <b>${pc(R.next.none)}</b>.`);}
  const fav=R.next.home>=R.next.away?'home':'away';
  return out(`Next goal: ${N.home} <b>${pc(R.next.home)}</b> · ${N.away} <b>${pc(R.next.away)}</b> · no more goals <b>${pc(R.next.none)}</b>. Edge: ${N[fav]}.<br>${MBA.why(D,S)}`);}
 // ---- goal in a time window
 let win=MBA.window(f,S,R);
  if(win||(!/how many|total/.test(f)&&/another goal|more goals|\bany (more )?goals?|goal (soon|coming)|will there be (a |any )?goals?|another one|\ba goal\b|before (full.?time|the end|\bft\b|the final whistle)/.test(f))){
  if(!win)win=[S.minute,R.end,'before the final whistle'];
  if(win[1]<=win[0]||(win[2]==='before half-time'&&S.minute>=45))return out(`That window has passed (${MBA.clock(S)}).`);
  const p=MBA.goalWithin(R,S,win[0],win[1]);
  return out(`Chance of a goal ${win[2]}: <b>${pc(p)}</b>. Expected goals left in the match: ${(MBA.expTotal(R)-S.hg-S.ag).toFixed(2)}.`);}
 // ---- both teams to score
 if(/both teams|btts|both (sides|score)|both to score|gg\b/.test(f)){
  const p=MBA.sum(R,(i,j)=>i>0&&j>0);
  return out(S.hg>0&&S.ag>0?`Both have already scored, so that's landed ✓.`:`Both teams to score: <b>${pc(p)}</b>${S.hg+S.ag?` (${S.hg>0?N.away:N.home} still need one)`:''}.`);}
 // ---- clean sheet / to nil
 if(/clean sheet|to nil|shut ?out|keep .*out|without conceding|concede/.test(f)){
  const s=side||'home',o=MBA.other(s),cur=o==='home'?S.hg:S.ag;
  if(cur>0)return out(`${N[s]} have already conceded (${S.hg}-${S.ag}), so no clean sheet.`);
  const p=MBA.sum(R,(i,j)=>(o==='home'?i:j)===0);
  return out(`${N[s]} clean sheet: <b>${pc(p)}</b>. ${N[s]} win to nil: <b>${pc(MBA.sum(R,(i,j)=>(o==='home'?i:j)===0&&(s==='home'?i>j:j>i)))}</b>.`);}
 // ---- over / under / how many goals
 const ln=f.match(/(over|under|more than|less than|fewer than|at least|plus)\s*(\d+(?:\.\d)?)/)||f.match(/(\d+(?:\.\d)?)\s*\+/);
 if(ln||/how many goals|total goals|goals total|over\b|under\b/.test(f)){
  let L=2.5,dir='over';
  if(ln){const v=parseFloat(ln[2]??ln[1]);const w=ln[2]!=null?ln[1]:'plus';
   if(w==='under'||w==='less than'||w==='fewer than'){dir='under';L=Number.isInteger(v)?v-0.5:v;}
   else if(w==='at least'||w==='plus')L=v-0.5;else L=Number.isInteger(v)?v+0.5:v;}
  if(side&&ln){const k=side==='home'?(i,j)=>i:(i,j)=>j,p=MBA.sum(R,(i,j)=>k(i,j)>L);
   return out(`${N[side]} ${dir} ${L} goals: <b>${pc(dir==='over'?p:1-p)}</b>.`);}
  const p=MBA.sum(R,(i,j)=>i+j>L),exp=MBA.expTotal(R);
  const lines=[0.5,1.5,2.5,3.5,4.5].filter(x=>x>S.hg+S.ag).slice(0,3).map(x=>`over ${x} ${pc(MBA.sum(R,(i,j)=>i+j>x))}`).join(' · ');
  return out((ln?`Total goals ${dir} ${L}: <b>${pc(dir==='over'?p:1-p)}</b>. `:'')+`Expected final total: <b>${exp.toFixed(2)}</b> (${S.hg+S.ag} so far). ${lines}.`);}
 // ---- red cards, penalties, VAR, corners, cards
 if(/red|sent off|penalt|\bpen\b|\bvar\b|corner|yellow|booking|card/.test(f)){
  const r=MBA.remShare(S,R),sc_=p=>1-Math.pow(1-Math.min(p,0.999),r),I=D.inc||{},bits=[];
  if(/red|sent off|card|booking|yellow/.test(f)&&I.red!=null)bits.push(`a red card from here: <b>${pc(sc_(I.red))}</b>`+(S.hr||S.ar?` (already ${S.hr+S.ar} so far)`:''));
  if(/yellow|booking/.test(f)&&I.yellows!=null)bits.push(`expected yellows over the whole match ~${I.yellows.toFixed(1)}`);
  if(/penalt|\bpen\b/.test(f)&&I.pen!=null)bits.push(`a penalty from here: <b>${pc(sc_(I.pen))}</b>`);
  if(/\bvar\b/.test(f)&&I.var!=null)bits.push(`a VAR overturn from here: <b>${pc(sc_(I.var))}</b>`);
  if(/corner/.test(f)&&I.corners!=null)bits.push(`expected corners over the match ~${I.corners.toFixed(1)}`+(S.hc!=null?` (${S.hc+S.ac} so far)`:''));
  if(bits.length)return out(`Chance of `+bits.join('; ')+'. Incidents are league-average priors scaled by the time left, so treat them as rough.');}
 // ---- will X score (again)
 if(side&&/(scor|goal|net|find the net|get one|bag)/.test(f)){
  const cur=side==='home'?S.hg:S.ag,p=MBA.sum(R,(i,j)=>(side==='home'?i:j)>cur);
  const xs=R.p.reduce((s,r,i)=>s+r.reduce((t,v,j)=>t+v*(side==='home'?i:j),0),0)-cur;
  return out(`${N[side]} score${cur?' again':''} before the end: <b>${pc(p)}</b> (expected ${xs.toFixed(2)} more).`);}
 // ---- who wins / will X win / draw
 if(/win|draw|beat|lose|losing|result|who.?s (going|gonna)|who (will|is going to)|favou?rite|tie|1x2|chance|odds|bet|tip|pick/.test(f)){
  const s=side,bet=/bet|tip|odds|lock|safe/.test(f)?'<br>(Educational model: probabilities, not promises. Never bet more than you can lose.)':'';
  if(/draw|tie/.test(f)&&!s)return out(`Draw: <b>${pc(res.draw)}</b>. ${MBA.why(D,S)}${bet}`);
  const best=Object.keys(res).reduce((a,b)=>res[a]>=res[b]?a:b);
  const head=s?`${N[s]} ${/lose|losing/.test(f)?'lose':'win'}: <b>${pc(/lose|losing/.test(f)?res[MBA.other(s)]:res[s])}</b>. `:'';
  return out(`${head}Right now: ${N.home} <b>${pc(res.home)}</b> · draw <b>${pc(res.draw)}</b> · ${N.away} <b>${pc(res.away)}</b>. `+
   `Brain's call: <b>${best==='draw'?'draw':N[best]+' win'}</b>.<br>${MBA.why(D,S)}${bet}`);}
 if(MBA.namedSomeone(f,S))return out(`I can't find that player in today's lineups${(S.players||[]).length?'':' (lineups not loaded for this match)'}. `+
  `Try the surname as ESPN spells it, or ask the <a href="${E(D.analyst||'#')}" target="_blank" rel="noopener">🧠 Claude analyst ↗</a> for a researched answer.`);
 return out(`That one needs real reasoning, which I don't do: I'm the instant maths agent. Ask the `+
  `<a href="${E(D.analyst||'#')}" target="_blank" rel="noopener">🧠 Claude analyst ↗</a> for a thought-through answer. Meanwhile, the live picture: ${N.home} <b>${pc(res.home)}</b> · draw <b>${pc(res.draw)}</b> · ${N.away} <b>${pc(res.away)}</b>, `+
  `predicted final <b>${R.pick[0]}</b>. Try one of the buttons below, or type "help".`);
};
"""

# DOM: floating button, chat panel, feed polling every 30 s.
AGENT_UI = r"""
const AD=JSON.parse(document.getElementById('agent-data').textContent);
let AS={state:'pre',status:'',minute:0,hg:0,ag:0,hr:0,ar:0,hs:null,as:null,hsot:null,asot:null,tl:[],...(AD.state||{})};
const $=s=>document.querySelector(s);
async function agentPoll(){try{let f=null;
 if(AD.src==='tsdb'){const r=await fetch(`https://www.thesportsdb.com/api/v1/json/123/lookupevent.php?id=${AD.id.slice(5)}`);
  const j=await r.json();const e=(j.events||[])[0];if(e)f=parseTsdb(e);}
 else{const days=[...new Set([AD.kickoff.slice(0,10),new Date().toISOString().slice(0,10)])];
  for(const d of days){const r=await fetch(`https://site.api.espn.com/apis/site/v2/sports/soccer/${AD.src}/scoreboard?dates=${d.replace(/-/g,'')}`);
   const j=await r.json();const ev=(j.events||[]).find(e=>String(e.id)===AD.id);if(ev){f=parseEspn(ev);break;}}
  try{const r=await fetch(`https://site.api.espn.com/apis/site/v2/sports/soccer/${AD.src}/summary?event=${AD.id}`);
   const pl=parseSummary(await r.json());if(pl.length)AS.players=pl;}catch(e){}}
 if(f){for(const k of Object.keys(f))if(f[k]!==undefined&&f[k]!==null&&!(Array.isArray(f[k])&&!f[k].length&&AS[k]&&AS[k].length))AS[k]=f[k];}
}catch(e){} agentStatus();}
function agentStatus(){const el=$('#mba-live');if(!el)return;
 el.textContent=(AS.state==='in'?'● ':'')+`${AD.home} ${AS.hg}–${AS.ag} ${AD.away} · ${MBA.clock(AS)}`;}
function agentSay(html,who){const m=document.createElement('div');m.className='mba-msg '+who;m.innerHTML=html;
 $('#mba-log').appendChild(m);$('#mba-log').scrollTop=1e9;}
function agentChips(list){$('#mba-chips').innerHTML='';for(const c of list){const b=document.createElement('button');
 b.textContent=c;b.onclick=()=>agentAsk(c);$('#mba-chips').appendChild(b);}}
async function agentAsk(q){if(!q.trim())return;agentSay(MBA.esc(q),'me');$('#mba-q').value='';
 const t=document.createElement('div');t.className='mba-msg bot typing';t.textContent='…';$('#mba-log').appendChild(t);
 await agentPoll();t.remove();const a=MBA.answer(q,AS,AD);agentSay(a.text,'bot');agentChips(a.chips);}
function agentOpen(o){$('#mba').classList.toggle('open',o);if(o)$('#mba-q').focus();}
document.body.insertAdjacentHTML('beforeend',`<button id="mba-fab" aria-label="Ask the brain">💬 Ask the brain</button>
<section id="mba" aria-label="Match agent"><header><div><b>Match Brain agent</b><small id="mba-live"></small></div>
<button id="mba-x" aria-label="Close">✕</button></header><div id="mba-log"></div><div id="mba-chips"></div>
<form id="mba-f"><input id="mba-q" placeholder="Ask about this match…" autocomplete="off"><button>Ask</button></form></section>`);
$('#mba-fab').onclick=()=>agentOpen(true);$('#mba-x').onclick=()=>agentOpen(false);
$('#mba-f').onsubmit=e=>{e.preventDefault();agentAsk($('#mba-q').value);};
agentStatus();agentSay(`Yo 👋 I'm watching <b>${MBA.esc(AD.home)} v ${MBA.esc(AD.away)}</b> live. Ask me anything about this game: `+
 `win chances, next goal, comebacks, scores, "what if" scenarios. I answer instantly from the maths.`+
 (AD.analyst?` For a researched, thought-through take (team news, lineups, reasoning), ask the `+
 `<a href="${MBA.esc(AD.analyst)}" target="_blank" rel="noopener">🧠 Claude analyst ↗</a>.`:''),'bot');agentChips(MBA.chips(AD,AS));
if(location.hash==='#ask')agentOpen(true);
agentPoll();setInterval(()=>{if(!document.hidden)agentPoll();},30000);
"""

AGENT_CSS = """
#mba-fab{position:fixed;right:16px;bottom:16px;z-index:50;border:0;border-radius:999px;padding:12px 18px;font:600 15px system-ui;
 background:#1f6feb;color:#fff;box-shadow:0 6px 20px rgba(0,0,0,.3);cursor:pointer}
#mba{position:fixed;right:16px;bottom:16px;z-index:51;width:min(400px,calc(100vw - 32px));height:min(600px,calc(100vh - 32px));
 display:none;flex-direction:column;background:#14161a;color:#eef0f3;border:1px solid #2b2f36;border-radius:18px;
 box-shadow:0 12px 40px rgba(0,0,0,.45);font:14px/1.45 system-ui,-apple-system,sans-serif;overflow:hidden}
#mba.open{display:flex}
#mba header{display:flex;justify-content:space-between;align-items:center;padding:12px 14px;border-bottom:1px solid #2b2f36}
#mba header small{display:block;color:#9aa3ad;font-size:12px;margin-top:2px}
#mba header button{background:none;border:0;color:#9aa3ad;font-size:18px;cursor:pointer}
#mba-log{flex:1;overflow-y:auto;padding:12px;display:flex;flex-direction:column;gap:8px}
.mba-msg{max-width:88%;padding:9px 12px;border-radius:14px;background:#22262d}
.mba-msg.me{align-self:flex-end;background:#1f6feb;color:#fff}
.mba-msg.typing{color:#9aa3ad}.mba-msg a{color:#7cb4ff}
#mba-chips{display:flex;gap:6px;overflow-x:auto;padding:0 12px 8px}
#mba-chips button{flex:none;border:1px solid #2b2f36;background:#1b1e23;color:#cfd5dc;border-radius:999px;padding:6px 10px;font:13px system-ui;cursor:pointer}
#mba-f{display:flex;gap:8px;padding:10px 12px;border-top:1px solid #2b2f36}
#mba-q{flex:1;min-width:0;background:#0f1114;color:#eef0f3;border:1px solid #2b2f36;border-radius:10px;padding:10px;font:16px system-ui}
#mba-f button{border:0;border-radius:10px;background:#1f6feb;color:#fff;padding:0 14px;font:600 14px system-ui}
@media (max-width:520px){#mba{right:0;bottom:0;width:100vw;height:85vh;border-radius:18px 18px 0 0}}
"""


def agent_data(m: dict) -> dict:
    """What the browser agent needs to know about one board match."""
    p = m.get("_pred") or {}
    src = "tsdb" if m["league"] == "mar.1" else ESPN_CODES.get(m["league"])
    rates = p.get("pre_match") or {"lam": p["expected_goals"]["home"], "mu": p["expected_goals"]["away"]}
    pre = m.get("pre_result") or p.get("result")
    inc = p.get("incidents") or {}
    from .board import ANALYST_URL
    d = {"id": m["id"], "src": src, "analyst": ANALYST_URL, "home": m["home"], "away": m["away"], "kickoff": m["kickoff"],
         "lam": round(float(rates["lam"]), 4), "mu": round(float(rates["mu"]), 4),
         "pre": {k: round(float(v), 4) for k, v in (pre or {"home": 1 / 3, "draw": 1 / 3, "away": 1 / 3}).items()},
         "pick": max(pre, key=pre.get) if pre else None, "score": m.get("pre_score"),
         "inc": {"red": inc.get("cards", {}).get("red_any"), "pen": inc.get("penalty", {}).get("any"),
                 "var": inc.get("var", {}).get("any_overturn"), "yellows": inc.get("cards", {}).get("expected_yellows"),
                 "corners": inc.get("corners", {}).get("expected")}}
    if m.get("_live"):
        st = m.get("stats") or {}
        sh, sa = st.get("home", {}), st.get("away", {})
        d["state"] = {"state": "in", "status": m.get("status", ""), "minute": m.get("minute", 0),
                      "hg": m["score"][0], "ag": m["score"][1],
                      "hr": sum(1 for i in m.get("incidents", []) if i.get("kind") == "red" and i.get("side") == "home"),
                      "ar": sum(1 for i in m.get("incidents", []) if i.get("kind") == "red" and i.get("side") == "away"),
                      "hs": sh.get("shots"), "as": sa.get("shots"), "hsot": sh.get("sot"), "asot": sa.get("sot")}
    return d


def agent_html(m: dict) -> str:
    """Script + styles to append to a match page (before </body>)."""
    data = json.dumps(agent_data(m), default=float).replace("</", "<\\/")
    return (f"<style>{AGENT_CSS}</style><script id='agent-data' type='application/json'>{data}</script>"
            f"<script>{LIVE_ENGINE}{FEED_JS}{AGENT_LOGIC}{AGENT_UI}</script>")
