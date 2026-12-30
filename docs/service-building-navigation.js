// EV-gou-youto.pdf, 3F plan: the service-building EV hall has an exterior
// approach. User confirmed general access and the outdoor leg on 2026-12-09.
// Only 2F/3F stops are registered; no 1F service or northern staff route.
{
 const data=mobilityData;
 const nodes={...confirmedNavigation.nodes,...additionalNavigation.nodes,...data.nodes};
 const add=(id,floor,point,label)=>{const n={map:'outpatient:'+floor,id:id.split('::')[1],floor,point,displayPoint:point,label};data.nodes[id]=n;data.points[id]=point;nodes[id]=n;return id;};
 const walk=(a,b)=>data.edges.push([a,b,Math.hypot(nodes[a].point[0]-nodes[b].point[0],nodes[a].point[1]-nodes[b].point[1])]);
 const lift2=add('outpatient:2::serviceBuildingEV26',2,[1768,947],'サービス棟EV（26号機）');
 const approach2=add('outpatient:2::serviceEV26Hall',2,[1768,887.8],'サービス棟2階 EVホール');
 walk('outpatient:2::memoGreen5',approach2);walk(approach2,lift2);
 const door2=add('outpatient:2::serviceBuildingDoor2',2,[1775.4,850],'3号館2階 通路の扉');
 const cut=[];let doorJoined=false;
 for(const [a,b,cost]of data.edges){const p=nodes[a],q=nodes[b];if(p?.floor===2&&q?.floor===2&&Math.abs(p.point[0]-1775.4)<.01&&Math.abs(q.point[0]-1775.4)<.01&&Math.min(p.point[1],q.point[1])<850&&Math.max(p.point[1],q.point[1])>850){cut.push([a,door2,Math.abs(p.point[1]-850)],[door2,b,Math.abs(q.point[1]-850)]);doorJoined=true;}else cut.push([a,b,cost]);}
 if(!doorJoined)throw new Error('3号館2階の扉は既存の共用通路に接続する必要があります');data.edges=cut;

 // Right-end exit (user corrected its position 2026-12-10) via the passage between the women's toilet and shop.
 const passage2=add('outpatient:2::servicePublicPassage2',2,[1775.4,877],'女子トイレ・売店間の通路');
 const inside2=add('outpatient:2::servicePublicEntrance2Inside',2,[1849,877],'3号館2階 出入口の院内側');
 const gate2=add('outpatient:2::servicePublicEntrance2',2,[1861,877],'出入口（3号館2階）');
 const exterior2=add('outpatient:2::servicePublicEntrance2Outside',2,[1866,877],'3号館2階 出入口の屋外側');
 for(const [a,b]of [['outpatient:2::memoGreen5',passage2],[passage2,inside2],[inside2,gate2],[gate2,exterior2]])walk(a,b);
 data.destinations.push({ref:gate2,name:'出入口（3号館2階）',code:'出入口',floor:2,type:'entrance',point:[1861,877],hitBounds:[1842,864,48,26],detail:{building:'3号館（サービス棟）',aliases:'3号館2階 女子トイレ グリーンリーブスモール コンビニ間 さんごうかん にかい でいりぐち しゅつにゅうぐち'}});

 // Join the recorded OUTSIDE of the after-hours doorway. There is no indoor
 // edge from the hospital corridor, laundry or lost-property room to this hall.
 const outside=add('outpatient:3::serviceEV26Outside',3,[1766,883.3],'サービス棟EV前の屋外通路');
 const gap=add('outpatient:3::serviceEV26BuildingGap',3,[1766,826],'病院とサービス棟の間の屋外通路');
 const porch=add('outpatient:3::serviceEV26Porch',3,[1792,826],'サービス棟EVホール南側の屋外通路');
 const entrance=add('outpatient:3::serviceEV26Entrance',3,[1792,806],'サービス棟3階 EVホール出入口');
 const hall=add('outpatient:3::serviceEV26Hall',3,[1792,794],'サービス棟3階 EVホール');
 const boarding=add('outpatient:3::serviceEV26Boarding',3,[1813,794],'サービス棟3階 EV乗り場前');
 const lift3=add('outpatient:3::serviceBuildingEV26',3,[1813,764],'サービス棟EV（26号機）');
 for(const [a,b]of [['outpatient:3::mobCross3-1738.6-883.3',outside],[outside,gap],[gap,porch],[porch,entrance],[entrance,hall],[hall,boarding],[boarding,lift3]])walk(a,b);
 data.vertical.push([lift2,lift3,500,'elevator']);
 data.serviceBuildingEV26={floors:[2,3],publicPassageConfirmedOn:'2026-12-09',outdoorApproachConfirmedOn:'2026-12-09',source:'EV-gou-youto.pdf 3F / byouin-heimenzu.pdf p11',boarding:{2:lift2,3:lift3}};
}

// Passage schedules confirmed by the user, 2026-12-09. Japan time.
const serviceBuildingPassages={
 entrance2:{name:'出入口（3号館2階）',regular:'毎日 7:00–20:00',weekday:[420,1200]},
 hall3:{name:'3号館EVホール',regular:'毎日 7:00–20:00',weekday:[420,1200]},
 door2:{name:'2階 トイレ・売店間の扉',regular:'平日 8:00–18:00／土曜 8:00–13:00（日曜・祝日閉鎖）',weekday:[480,1080],saturday:[480,780]}
};
const serviceBuildingClockFormatter=new Intl.DateTimeFormat('en-GB',{timeZone:'Asia/Tokyo',year:'numeric',month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit',hourCycle:'h23'});
const serviceBuildingClockCache={minute:null,values:new Map()};
function serviceBuildingPassageState(kind,date=new Date()){
 const minute=Math.floor(date.getTime()/60000);if(serviceBuildingClockCache.minute!==minute){serviceBuildingClockCache.minute=minute;serviceBuildingClockCache.values.clear();}
 if(!serviceBuildingClockCache.values.has(kind))serviceBuildingClockCache.values.set(kind,calculateServiceBuildingPassageState(kind,date));return serviceBuildingClockCache.values.get(kind);
}
function calculateServiceBuildingPassageState(kind,date){
 const info=serviceBuildingPassages[kind];if(!info)return null;
 const parts=Object.fromEntries(serviceBuildingClockFormatter.formatToParts(date).map(p=>[p.type,p.value]));
 const day=new Date(Date.UTC(+parts.year,+parts.month-1,+parts.day)).getUTCDay(),minute=+parts.hour*60+(+parts.minute),key=parts.month+'-'+parts.day;
 let interval=info.weekday;
 if(kind==='door2'){
  const calendar=typeof japanHolidayDates!=='undefined'?japanHolidayDates:typeof entranceHolidayDates!=='undefined'?entranceHolidayDates:{};
  if(!calendar[parts.year]&&day!==0)return {name:info.name,state:'unknown',closed:true,label:'要確認',today:'要確認',regular:info.regular};
  if(day===0||calendar[parts.year]?.includes(key))interval=null;else if(day===6)interval=info.saturday;
 }
 if(!interval)return {name:info.name,state:'closed',closed:true,closedToday:true,label:'閉鎖中',today:'閉鎖',regular:info.regular};
 const [open,close]=interval,closed=minute<open||minute>=close,state=closed?'closed':minute>=close-10?'soon-close':'open',fmt=n=>Math.floor(n/60)+':'+String(n%60).padStart(2,'0');
 return {name:info.name,state,closed,label:closed?'閉鎖中':state==='soon-close'?'まもなく閉鎖':'利用可能',today:fmt(open)+'–'+fmt(close),regular:info.regular};
}
function serviceBuildingEdgeAllowed(u,v,date=new Date(),nodes={}){
 if([u,v].includes('outpatient:2::servicePublicEntrance2')&&serviceBuildingPassageState('entrance2',date).closed)return false;
 const a=nodes[u],b=nodes[v],floor=n=>n?.floor||Number(n?.map?.split(':')[1]);
 const doorCross=(f,x,y)=>{if(floor(a)!==f||floor(b)!==f)return false;const p=a.point,q=b.point;if(!p||!q)return false;if(Math.hypot(p[0]-x,p[1]-y)<.1||Math.hypot(q[0]-x,q[1]-y)<.1)return true;if((p[1]<y)===(q[1]<y)||Math.abs(p[1]-q[1])<.001)return false;return Math.abs(p[0]+(q[0]-p[0])*(y-p[1])/(q[1]-p[1])-x)<.1;};
 if((doorCross(3,1792,806)||[u,v].some(id=>id.includes('::serviceBuildingEV26'))&&floor(a)!==floor(b))&&serviceBuildingPassageState('hall3',date).closed){
  if(doorCross(3,1792,806))return false;
  if([u,v].some(id=>id.includes('::serviceBuildingEV26'))&&floor(a)!==floor(b))return false;
 }
 return !doorCross(2,1775.4,850)||!serviceBuildingPassageState('door2',date).closed;
}
function serviceBuildingPassageSignature(date=new Date()){return ['hall3','door2','entrance2'].map(k=>serviceBuildingPassageState(k,date).closed).join('|');}
function serviceBuildingClosedRouteNotice(from,to,graph,path,date=new Date()){
 if(!graph||path?.length||!serviceBuildingPassageState('hall3',date).closed||!serviceBuildingPassageState('door2',date).closed)return null;
 const south=ref=>{if(ref==='services::green')return true;const n=graph.nodes[ref],f=n?.floor||Number(n?.map?.split(':')[1]),p=n?.point;return f===2&&p&&p[0]>1742&&p[0]<1880&&p[1]>850&&p[1]<1015;};
 return south(from)!==south(to)?{blocked:true,planningOnly:true,text:'3号館への出入口は現在閉鎖中のため、案内できません。'}:null;
}
function drawServiceBuildingDoorStates(svg,date=new Date()){
 if(mapUI.floor===2&&serviceBuildingPassageState('entrance2',date).closed)svg.append(svgNode('path',{d:'M1861.5 871.5V883.5',fill:'none',stroke:'#c3353b','stroke-width':2,'pointer-events':'none','data-service-door':'entrance2',role:'img','aria-label':'3号館2階 出入口 閉鎖中'}));
 for(const [kind,floor,x,y]of [['hall3',3,1792,806],['door2',2,1775.4,850]]){
  if(mapUI.floor!==floor)continue;const state=serviceBuildingPassageState(kind,date);if(!state.closed)continue;
  svg.append(svgNode('path',{d:`M${x-11} ${y}H${x+11}`,fill:'none',stroke:state.state==='unknown'?'#657c87':'#c3353b','stroke-width':2,'pointer-events':'none','data-service-door':kind,role:'img','aria-label':state.name+' '+state.label}));
 }
}
