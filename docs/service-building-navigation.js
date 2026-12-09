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
