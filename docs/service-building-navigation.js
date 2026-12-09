// Service-building plan, byouin-heimenzu.pdf p11; general passage confirmed
// by the user on 2026-12-09. Only 2F/3F public approaches are registered.
// 1F staff/service areas and the northern 3F staff corridor are not connected.
{
 const data=mobilityData;
 const nodes={...confirmedNavigation.nodes,...additionalNavigation.nodes,...data.nodes};
 const add=(id,floor,point,label)=>{const n={map:'outpatient:'+floor,id:id.split('::')[1],floor,point,displayPoint:point,label};data.nodes[id]=n;data.points[id]=point;nodes[id]=n;return id;};
 const walk=(a,b)=>data.edges.push([a,b,Math.hypot(nodes[a].point[0]-nodes[b].point[0],nodes[a].point[1]-nodes[b].point[1])]);
 const lift2=add('outpatient:2::serviceBuildingEV26',2,[1768,947],'サービス棟EV（26号機）');
 const approach2=add('outpatient:2::serviceEV26Hall',2,[1768,887.8],'サービス棟2階 EVホール');
 walk('outpatient:2::memoGreen5',approach2);walk(approach2,lift2);
 const join=add('outpatient:3::serviceEV26BridgeJoin',3,[1738.6,794],'サービス棟への渡り廊下6');
 // Split the existing indoor corridor exactly at the bridge opening. Do not
 // connect through the outdoor entrance, lost-property room or staff corridor.
 const edges=[];let joined=false;
 for(const [a,b,cost] of data.edges){const x=nodes[a],y=nodes[b];if(x?.floor===3&&y?.floor===3&&Math.abs(x.point[0]-1738.6)<.01&&Math.abs(y.point[0]-1738.6)<.01&&Math.min(x.point[1],y.point[1])<794&&Math.max(x.point[1],y.point[1])>794){edges.push([a,join,Math.abs(x.point[1]-794)],[join,b,Math.abs(y.point[1]-794)]);joined=true;}else edges.push([a,b,cost]);}
 if(!joined)throw new Error('Service EV26 bridge must join the recorded indoor corridor');data.edges=edges;
 const front=add('outpatient:3::serviceEV26Vestibule',3,[1752,794],'サービス棟3階 前室');
 const corner=add('outpatient:3::serviceEV26HallWest',3,[1752,834.3],'サービス棟3階 EVホール');
 const hall=add('outpatient:3::serviceEV26Hall',3,[1768,834.3],'サービス棟3階 EVホール');
 const lift3=add('outpatient:3::serviceBuildingEV26',3,[1768,794],'サービス棟EV（26号機）');
 for(const [a,b]of [[join,front],[front,corner],[corner,hall],[hall,lift3]])walk(a,b);
 data.vertical.push([lift2,lift3,500,'elevator']);
 data.serviceBuildingEV26={floors:[2,3],publicPassageConfirmedOn:'2026-12-09',source:'byouin-heimenzu.pdf p11',boarding:{2:lift2,3:lift3}};
}
