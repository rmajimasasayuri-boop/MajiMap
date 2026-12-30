// Editing affects only this browser's history, never its saved favorites.
(function(){
 if(reviewEmbedded)return;
 const list=ui('recentPlaces'),heading=ui('searchChoices').querySelector('.recent-heading');
 let editing=false;const selected=new Set();
 for(const [key,read] of [[searchHistoryKey,readPlaceHistory],[visitorFavoritesKey,readPlaceFavorites]]){
  try{if(localStorage.getItem(key)!==null)localStorage.setItem(key,JSON.stringify(read()));}catch{}
 }
 const edit=document.createElement('button');edit.id='editPlaceHistory';edit.type='button';edit.textContent='編集';edit.setAttribute('aria-controls','recentPlaces historyEditActions');edit.setAttribute('aria-expanded','false');
 const title=document.createElement('span');title.textContent='履歴';heading.replaceChildren(title,edit);
 const actions=document.createElement('div');actions.id='historyEditActions';actions.hidden=true;
 const remove=document.createElement('button');remove.id='deleteSelectedHistory';remove.type='button';remove.textContent='選択した履歴を削除';remove.disabled=true;actions.append(remove);heading.insertBefore(actions,edit);
 const status=document.createElement('p');status.id='historyDeleteStatus';status.setAttribute('role','status');status.hidden=true;list.after(status);
 function syncActions(){remove.disabled=selected.size===0;remove.setAttribute('aria-label','選択した履歴を削除（'+selected.size+'件）');}
 function decorate(){
  const refs=readPlaceHistory();for(const ref of selected)if(!refs.includes(ref))selected.delete(ref);
  if(!refs.length){editing=false;selected.clear();}
  list.dataset.editing=String(editing);edit.hidden=!refs.length;edit.textContent=editing?'完了':'編集';edit.setAttribute('aria-expanded',String(editing));actions.hidden=!editing;
  for(const row of list.querySelectorAll('.history-place-row')){
   const primary=row.querySelector('button[data-ref]');if(!primary)continue;
   const ref=primary.dataset.ref;row.dataset.historyRef=ref;row.dataset.checked=String(selected.has(ref));
   const star=row.querySelector('.history-star');if(star)star.hidden=editing;
   let label=row.querySelector('.history-check');
   if(!editing){label?.remove();continue;}
   if(!label){
    label=document.createElement('label');label.className='history-check';
    const input=document.createElement('input');input.type='checkbox';input.dataset.ref=ref;input.setAttribute('aria-label',primary.textContent+'を削除対象に選択');
    input.onchange=()=>{if(input.checked)selected.add(ref);else selected.delete(ref);row.dataset.checked=String(input.checked);syncActions();};
    label.append(input);row.append(label);
   }
   label.querySelector('input').checked=selected.has(ref);
  }
  syncActions();
 }
 function finishEditing(){editing=false;selected.clear();status.hidden=true;decorate();}
 edit.onclick=()=>{if(editing)finishEditing();else{editing=true;selected.clear();status.hidden=true;decorate();}};
 remove.onclick=()=>{
  if(!selected.size)return;
  const remaining=readPlaceHistory().filter(ref=>!selected.has(ref));
  try{localStorage.setItem(searchHistoryKey,JSON.stringify(remaining));}
  catch{status.textContent='履歴を削除できませんでした。ブラウザの保存設定を確認してください。';status.hidden=false;return;}
  selected.clear();status.hidden=true;if(!remaining.length)editing=false;updateSearchChoices();
  list.querySelector('input')?.focus({preventScroll:true});
 };
 list.addEventListener('click',event=>{
  if(!editing)return;
  const primary=event.target.closest('button[data-ref]');if(!primary)return;
  event.preventDefault();event.stopImmediatePropagation();primary.closest('.history-place-row').querySelector('input[type=checkbox]').click();
 },true);
 const append=appendHistoryStars;appendHistoryStars=function(){append();decorate();};
 const panel=togglePlacePanel;togglePlacePanel=function(open,...args){if(!open&&editing)finishEditing();return panel(open,...args);};
 ui('searchCandidateList').addEventListener('click',finishEditing);ui('findPlace').addEventListener('input',finishEditing);
 updateSearchChoices();
})();
