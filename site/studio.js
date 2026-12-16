(() => {
  const root = document.getElementById('studio');
  const panel = document.getElementById('panel');
  const options = document.getElementById('preset');
  const settings = document.getElementById('toggle-panel');
  const expand = document.getElementById('expand');
  function controls(open) {
    panel.hidden = !open;
    settings.setAttribute('aria-expanded',String(open));
    root.classList.toggle('editing',open);
  }
  settings.onclick = () => controls(panel.hidden);
  function step(direction) {
    options.selectedIndex = (options.selectedIndex + direction + options.length) % options.length;
    options.dispatchEvent(new Event('change',{bubbles:true}));
    SiteEffects.reveal(options);
  }
  document.getElementById('prev').onclick = () => step(-1);
  document.getElementById('next').onclick = () => step(1);
  let timer;
  function wake() {
    clearTimeout(timer);
    root.classList.remove('idle');
    if(root.classList.contains('expanded')) timer=setTimeout(()=>root.classList.add('idle'),2400);
  }
  function toggleView() {
    if (!panel.hidden) controls(false);
    const wide = root.classList.toggle('expanded');
    const label = wide ? 'Exit full view' : 'Full view';
    expand.title=label;
    expand.setAttribute('aria-label',label);
    expand.querySelector('use').setAttribute('href',wide?'#shrink':'#enlarge');
    if (wide) expand.blur();
    wake();
  }
  expand.onclick=toggleView;
  root.addEventListener('pointermove',wake);
  root.addEventListener('pointerdown',wake);
  document.addEventListener('keydown',event=>{
    wake();
    if(settings.hidden||event.altKey||event.ctrlKey||event.metaKey) return;
    if(event.key==='Escape'){
      if(root.classList.contains('expanded')) { toggleView(); expand.focus(); }
      else if(!panel.hidden){ controls(false);settings.focus(); }
    }
    if(event.target.matches?.('input,select')) return;
    if (!root.classList.contains('expanded') && event.key.toLowerCase()==='h') controls(panel.hidden);
    if (event.key.toLowerCase()==='p') document.getElementById('save').click();
    if (event.code==='Space' && !event.target.closest?.('button,a,summary')) {
      event.preventDefault();
      document.getElementById('pause').click();
    }
    if (+event.key>0 && +event.key<=options.length) {
      options.selectedIndex=Number(event.key)-1;
      options.dispatchEvent(new Event('change'));
    }
  });
  const pause = document.getElementById('pause');
  const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)');
  function updatePlaybackLabel() {
    pause.title = pause.getAttribute('aria-pressed') === 'true' ? 'Play' : 'Pause';
    pause.setAttribute('aria-label', pause.title);
  }
  // The simulation reads this initial state when it starts.
  pause.setAttribute('aria-pressed', String(reduceMotion.matches));
  updatePlaybackLabel();
  pause.addEventListener('click', updatePlaybackLabel);
  reduceMotion.addEventListener('change', event => {
    if (event.matches && pause.getAttribute('aria-pressed') !== 'true') pause.click();
  });
  // Capture only pixels from the simulation, even with the controls open.
  document.getElementById('save').onclick = () => {
    const canvas=root.querySelector('#stage canvas');
    const link=document.createElement('a');
    link.href=canvas.toDataURL('image/png');
    link.download=document.title.toLowerCase().replaceAll(' ','-')+'-'+options.value+'.png';
    link.click();
  };
})();
