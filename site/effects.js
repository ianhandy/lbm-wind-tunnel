/* Load with defer. Sites own their data, labels and outcomes. */
window.SiteEffects = (() => {
  const motion = matchMedia('(prefers-reduced-motion: no-preference)');
  const timers = new WeakMap();
  const bound = new WeakSet();
  function play(node, frames, duration) {
    if (!motion.matches || !node.animate) return;
    return node.animate(frames, {duration, easing:'ease-out'});
  }
  function pop(node) {
    play(node, [{scale:.75,opacity:.3},{scale:1.15},{scale:1}], 310);
  }
  function reveal(node) {
    play(node, [{opacity:0,translate:'0 .45em'},{opacity:1,translate:'0 0'}], 260);
  }
  function shake(node) {
    play(node, [0,-6,5,-4,3,0].map(x => ({translate:x+'px 0'})), 330);
  }
  function burst(node) {
    if (!motion.matches || !node.animate) return;
    const rect = node.getBoundingClientRect();
    const colors = ['#ffb44c','#61c4dd','#fc6881','#8aca72','#ad8ffa'];
    const layer = document.createElement('div');
    layer.setAttribute('aria-hidden','true');
    layer.style.cssText = 'position:fixed;inset:0;overflow:hidden;pointer-events:none;z-index:9999';
    (node.closest('dialog') || document.body).append(layer);
    for (let i=0;i<32;i++) {
      const bit = document.createElement('i');
      const dx = (Math.random()-.5)*240, dy = -32-Math.random()*98;
      bit.style.cssText = 'position:absolute;width:6px;height:10px;left:'+(rect.x+rect.width/2)+'px;top:'+(rect.y+rect.height/2)+'px;background:'+colors[i%5];
      layer.append(bit);
      bit.animate([
        {transform:'translate(0,0) rotate(0deg)',offset:0},
        {transform:'translate('+dx*.68+'px,'+dy+'px) rotate(180deg)',offset:.4},
        {transform:'translate('+dx+'px,70px) rotate(420deg)',opacity:0}
      ],{duration:650+Math.random()*280,fill:'forwards'});
    }
    setTimeout(()=>layer.remove(),960);
  }
  function clear(field) {
    if (!field.value) return;
    const value=field.value;
    field.focus();
    const erase=()=>{
      if(field.value!==value) return;
      field.value='';
      field.dispatchEvent(new Event('input',{bubbles:true}));
    };
    const fade=play(field,[{opacity:1},{opacity:0,filter:'blur(5px)'}],155);
    if(fade) setTimeout(erase,155);
    else erase();
  }
  function dismiss(toast) {
    clearTimeout(timers.get(toast));
    toast.removeAttribute('data-open');
  }
  function notify(toast, message, delay=3200) {
    dismiss(toast);
    toast.setAttribute('data-open','');
    toast.querySelector('[role=status]').textContent=message;
    if (delay>0) timers.set(toast,setTimeout(()=>dismiss(toast),delay));
  }
  function disclosure(root) {
    const trigger = root.querySelector('[aria-expanded]');
    const toggle = open => trigger.setAttribute('aria-expanded',String(open));
    trigger.addEventListener('click',()=>toggle(trigger.getAttribute('aria-expanded')!=='true'));
    root.addEventListener('keydown',event=>{
      if (event.key==='Escape' && trigger.getAttribute('aria-expanded')==='true') {
        toggle(false);
        trigger.focus();
      }
    });
    root.addEventListener('focusout',event=>{ if(!root.contains(event.relatedTarget)) toggle(false); });
    document.addEventListener('click',event=>{ if(!trigger.contains(event.target)) toggle(false); });
  }
  function tilt(root) {
    const surface = root.querySelector('[data-surface]');
    if (!surface) return;
    root.addEventListener('pointermove',event=>{
      if (!motion.matches || event.pointerType!=='mouse') return;
      const b=root.getBoundingClientRect();
      surface.style.setProperty('--ry',((event.clientX-b.left)/b.width-.5)*12+'deg');
      surface.style.setProperty('--rx',(.5-(event.clientY-b.top)/b.height)*12+'deg');
    });
    const reset=()=>['--rx','--ry'].forEach(name=>surface.style.removeProperty(name));
    root.addEventListener('pointerleave',reset);
    root.addEventListener('pointercancel',reset);
  }
  function init(scope=document) {
    scope.querySelectorAll('[data-fx]').forEach(el=>{
      if(bound.has(el)) return;
      bound.add(el);
      const has=name=>el.dataset.fx.split(/\s+/).includes(name);
      if(has('tilt')) tilt(el);
      if(has('plus')||has('dropdown')) disclosure(el);
      if(has('confetti')) el.addEventListener('click',()=>burst(el));
      if(has('clear')) el.querySelector('button').addEventListener('click',()=>clear(el.querySelector('input')));
      if(has('toast')) el.querySelector('[data-dismiss]')?.addEventListener('click',()=>dismiss(el));
      if(has('toggle')) el.addEventListener('click',()=>el.setAttribute('aria-pressed',String(el.getAttribute('aria-pressed')!=='true')));
    });
  }
  init();
  return {init, pop, reveal, shake, burst, clear, notify, dismiss};
})();
