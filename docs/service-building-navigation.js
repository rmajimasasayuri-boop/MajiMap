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
 // Join the recorded OUTSIDE of the after-hours doorway. There is no indoor
 // edge from the hospital corridor, laundry or lost-property room to this hall.
 const outside=add('outpatient:3::serviceEV26Outside',3,[1768,883.3],'サービス棟EV前の屋外通路');
 const entrance=add('outpatient:3::serviceEV26Entrance',3,[1768,858],'サービス棟3階 EVホール出入口');
 const hall=add('outpatient:3::serviceEV26Hall',3,[1768,834.3],'サービス棟3階 EVホール');
 const lift3=add('outpatient:3::serviceBuildingEV26',3,[1768,794],'サービス棟EV（26号機）');
 for(const [a,b]of [['outpatient:3::mobCross3-1738.6-883.3',outside],[outside,entrance],[entrance,hall],[hall,lift3]])walk(a,b);
 data.vertical.push([lift2,lift3,500,'elevator']);
 data.serviceBuildingEV26={floors:[2,3],publicPassageConfirmedOn:'2026-12-09',outdoorApproachConfirmedOn:'2026-12-09',source:'EV-gou-youto.pdf 3F / byouin-heimenzu.pdf p11',boarding:{2:lift2,3:lift3}};
}
// The outdoor transition matters when choosing the route; keep it visible in
// planning, using the existing planning-only notice behavior during navigation.
if(typeof routeEntranceNotice==='function'){
 const originalEntranceNotice=routeEntranceNotice;
 routeEntranceNotice=function(from,to,graph,path,date=new Date()){
  const notice=originalEntranceNotice(from,to,graph,path,date);
  if(notice?.blocked||!path.includes('outpatient:3::serviceEV26Outside'))return notice;
  return {...notice,blocked:false,planningOnly:true,text:'サービス棟EVを利用するため、3階でいったん屋外通路を通ります。'+(notice?.text||'')};
 };
}
