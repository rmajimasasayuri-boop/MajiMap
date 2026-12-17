// History deletion changes only this browser's recent-place list.
(function(){
 if(reviewEmbedded)return;
 const list=ui('recentPlaces'),distance=72;
 let openRef=null,gesture=null,suppressedRef=null,suppressUntil=0;
 // Retain the first five existing entries in their current order.
 for(const [key,read] of [[searchHistoryKey,readPlaceHistory],[visitorFavoritesKey,readPlaceFavorites]]){
  try{if(localStorage.getItem(key)!==null)localStorage.setItem(key,JSON.stringify(read()));}catch{}
 }
 const status=document.createElement('p');status.id='historyDeleteStatus';status.setAttribute('role','status');status.hidden=true;list.after(status);
 function setOpen(ref){
  openRef=ref;
  for(const row of list.querySelectorAll('.history-place-row')){
   const opened=row.dataset.historyRef===ref,button=row.querySelector('.history-delete');
   row.dataset.open=String(opened);delete row.dataset.dragging;
   if(button){button.hidden=!opened;button.tabIndex=opened?0:-1;}
   const content=row.querySelector('.history-row-content');if(content){content.style.transform='';content.style.transition='';}
  }
 }
 function remove(ref){
  try{localStorage.setItem(searchHistoryKey,JSON.stringify(readPlaceHistory().filter(id=>id!==ref)));}
  catch{status.textContent='履歴を削除できませんでした。ブラウザの保存設定を確認してください。';status.hidden=false;return;}
  openRef=null;status.hidden=true;updateSearchChoices();
 }
 function decorate(){
  for(const row of list.querySelectorAll('.history-place-row')){
   if(row.querySelector('.history-row-content'))continue;
   const primary=row.querySelector('button[data-ref]');if(!primary)continue;
   const ref=primary.dataset.ref,d=destinationList.find(p=>p.ref===ref);row.dataset.historyRef=ref;
   const content=document.createElement('div');content.className='history-row-content';content.append(...row.children);
   const button=document.createElement('button');button.type='button';button.className='history-delete';button.textContent='削除';button.setAttribute('aria-label',placeListText(d)+'を履歴から削除');button.onclick=()=>remove(ref);
   primary.setAttribute('aria-keyshortcuts','ArrowLeft');row.append(button,content);
  }
  if(openRef&&!readPlaceHistory().includes(openRef))openRef=null;
  setOpen(openRef);
 }
 const append=appendHistoryStars;appendHistoryStars=function(){append();decorate();};
 list.addEventListener('pointerdown',event=>{
  if(event.button!==0||event.target.closest('.history-delete'))return;
  const row=event.target.closest('.history-place-row');if(!row)return;
  gesture={id:event.pointerId,row,ref:row.dataset.historyRef,x:event.clientX,y:event.clientY,initial:row.dataset.open==='true'?distance:0,active:false,offset:0};
 });
 list.addEventListener('pointermove',event=>{
  const g=gesture;if(!g||g.id!==event.pointerId)return;
  const dx=event.clientX-g.x,dy=event.clientY-g.y;
  if(!g.active){
   if(Math.abs(dy)>8&&Math.abs(dy)>=Math.abs(dx)){gesture=null;return;}
   if(Math.abs(dx)<=8||Math.abs(dx)<=Math.abs(dy)*1.2)return;
   g.active=true;setOpen(null);g.row.dataset.dragging='true';g.row.querySelector('.history-delete').hidden=false;g.row.setPointerCapture(event.pointerId);
  }
  event.preventDefault();g.offset=Math.max(0,Math.min(distance,g.initial-dx));
  const content=g.row.querySelector('.history-row-content');content.style.transition='none';content.style.transform='translateX('+(-g.offset)+'px)';
 },{passive:false});
 const finish=(event,cancelled=false)=>{
  const g=gesture;if(!g||g.id!==event.pointerId)return;gesture=null;
  if(!g.active)return;
  suppressedRef=g.ref;suppressUntil=performance.now()+350;
  if(g.row.hasPointerCapture(event.pointerId))g.row.releasePointerCapture(event.pointerId);
  setOpen(cancelled?null:g.offset>=distance/2?g.ref:null);
 };
 list.addEventListener('pointerup',event=>finish(event));list.addEventListener('pointercancel',event=>finish(event,true));
 list.addEventListener('click',event=>{
  const row=event.target.closest('.history-place-row');if(!row||event.target.closest('.history-delete'))return;
  if(row.dataset.historyRef===suppressedRef&&performance.now()<suppressUntil){event.preventDefault();event.stopImmediatePropagation();return;}
  if(row.dataset.open==='true'){event.preventDefault();event.stopImmediatePropagation();setOpen(null);}
 },true);
 list.addEventListener('keydown',event=>{
  const row=event.target.closest('.history-place-row');if(!row)return;
  if(event.key==='ArrowLeft'){event.preventDefault();setOpen(row.dataset.historyRef);row.querySelector('.history-delete').focus();}
  else if(event.key==='Escape'||event.key==='ArrowRight'){event.preventDefault();setOpen(null);row.querySelector('button[data-ref]').focus();}
 });
 document.addEventListener('pointerdown',event=>{if(!event.target.closest('#recentPlaces .history-place-row')&&openRef)setOpen(null);});
 updateSearchChoices();
})();
