// Videos load and play only while they are on screen.
(function () {
  var vids = Array.prototype.slice.call(document.querySelectorAll('video'));
  function start(v) {
    if (!v.getAttribute('src') && v.dataset.src) { v.src = v.dataset.src; }
    var p = v.play(); if (p && p.catch) { p.catch(function () {}); }
  }
  if ('IntersectionObserver' in window) {
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) { if (e.isIntersecting) { start(e.target); } else { e.target.pause(); } });
    }, { rootMargin: '250px 0px' });
    vids.forEach(function (v) { io.observe(v); });
  } else {
    vids.forEach(start);
  }

  // Pick an object (in Stage 2 or Stage 3): its videos change in both stages.
  var buttons = document.querySelectorAll('.picker button');
  var kinds = ['input', 'scene', 'cands', 'grasps', 'sim'];
  function show(key) {
    var o = window.OBJECTS[key];
    kinds.forEach(function (kind) {
      var v = document.getElementById('v-' + kind);
      v.poster = 'static/videos/' + kind + '_' + key + '.jpg';
      v.dataset.src = 'static/videos/' + kind + '_' + key + '.mp4';
      v.removeAttribute('src'); v.load();
      var r = v.getBoundingClientRect();
      if (r.bottom > -250 && r.top < window.innerHeight + 250) { start(v); }
    });
    document.getElementById('facts-2').innerHTML = o.stage2;
    document.getElementById('facts-3').innerHTML = o.stage3;
    buttons.forEach(function (b) { b.classList.toggle('on', b.dataset.key === key); });
  }
  buttons.forEach(function (b) { b.addEventListener('click', function () { show(b.dataset.key); }); });
})();
