/* Astronaut Yoyo Lab canvas renderer (Tools#6558). Draws the two body paths, the
 * axle circle, the string from its tangency point to the hand, and the
 * tangent-point switch the elastic turnaround produces at full extension.
 * Depends on yoyo_lab.js for the geometry of one sample; it holds no physics. */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory(require("./yoyo_lab.js"));
  } else {
    root.YoyoView = factory(root.YoyoLab);
  }
})(this, function (core) {
  "use strict";
  var SIDE_COLORS = { "1": "#22c55e", "-1": "#e879f9" };
  var MARGIN_PX = 20, TANGENT_DOT_PX = 4, MIN_AXLE_PX = 3;
  var HAND_DOT_PX = 4, AXLE_DOT_PX = 3;
  var PATH_WIDTH_PX = 2, STRING_WIDTH_PX = 2, DASH_PX = [5, 4];

  function sampleAt(run, index) {
    return {
      angle: run.angle_rad[index], length: run.length_m[index],
      side: run.wrap_side[index], axle: run.pos_axle[index]
    };
  }

  function nearestIndex(run, time) {
    var best = 0;
    for (var index = 1; index < run.time_s.length; index++) {
      if (Math.abs(run.time_s[index] - time) < Math.abs(run.time_s[best] - time)) best = index;
    }
    return best;
  }

  function drawBodyPath(ctx, shapes, key, colour, project) {
    ctx.strokeStyle = colour;
    ctx.lineWidth = PATH_WIDTH_PX;
    ctx.setLineDash([]);
    ctx.beginPath();
    shapes.forEach(function (shape, index) {
      var point = project(shape[key]);
      if (index) ctx.lineTo(point[0], point[1]);
      else ctx.moveTo(point[0], point[1]);
    });
    ctx.stroke();
  }

  function drawAxleAndString(ctx, shape, dashed, project, scale) {
    var axle = project(shape.axle), tangent = project(shape.tangent), hand = project(shape.hand);
    var colour = SIDE_COLORS[String(shape.side)] || "#94a3b8";
    ctx.strokeStyle = "#cbd5e1";
    ctx.lineWidth = 1.5;
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.arc(axle[0], axle[1], Math.max(shape.axle_radius * scale, MIN_AXLE_PX), 0, 2 * Math.PI);
    ctx.stroke();
    ctx.strokeStyle = colour;
    ctx.lineWidth = STRING_WIDTH_PX;
    ctx.setLineDash(dashed ? DASH_PX : []);
    ctx.beginPath();
    ctx.moveTo(tangent[0], tangent[1]);
    ctx.lineTo(hand[0], hand[1]);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = colour;
    ctx.beginPath();
    ctx.arc(tangent[0], tangent[1], TANGENT_DOT_PX, 0, 2 * Math.PI);
    ctx.fill();
  }

  function drawDot(ctx, point, colour, radius) {
    ctx.fillStyle = colour;
    ctx.beginPath();
    ctx.arc(point[0], point[1], radius, 0, 2 * Math.PI);
    ctx.fill();
  }

  // Before/after the elastic attachment: same axle, opposite tangency side.
  function drawSwitch(ctx, result, axleRadius, project, scale) {
    var event = result.turnaround;
    var axle = result.pos_axle[nearestIndex(result, event.time_s)];
    var drawn = [0, 1].map(function (index) {
      var shape = core.axleGeometry({
        angle: event.angles_rad[index], length: event.length_m,
        side: event.wrap_sides[index], axle: axle
      }, axleRadius);
      drawAxleAndString(ctx, shape, index === 0, project, scale);
      return shape;
    });
    var from = project(drawn[0].tangent), to = project(drawn[1].tangent);
    ctx.strokeStyle = "#f8fafc";
    ctx.lineWidth = 1.5;
    ctx.setLineDash([2, 2]);
    ctx.beginPath();
    ctx.moveTo(from[0], from[1]);
    ctx.lineTo(to[0], to[1]);
    ctx.stroke();
    ctx.setLineDash([]);
    return {
      before: drawn[0], after: drawn[1],
      side_before: event.wrap_sides[0], side_after: event.wrap_sides[1]
    };
  }

  function renderAxle(ctx, result, params) {
    var axleRadius = core.axleRadiusOf(params), count = result.length_m.length;
    if (!count) return { scale: 1, wrap_switches: [] };
    var shapes = [], index;
    for (index = 0; index < count; index++) {
      shapes.push(core.axleGeometry(sampleAt(result, index), axleRadius));
    }
    var xs = [], ys = [];
    shapes.forEach(function (shape) {
      xs.push(shape.hand[0], shape.axle[0] - axleRadius, shape.axle[0] + axleRadius);
      ys.push(shape.hand[1], shape.axle[1] - axleRadius, shape.axle[1] + axleRadius);
    });
    var x0 = Math.min.apply(null, xs), y0 = Math.min.apply(null, ys);
    var span = Math.max(Math.max.apply(null, xs) - x0, Math.max.apply(null, ys) - y0) || 1;
    var scale = (Math.min(ctx.canvas.width, ctx.canvas.height) - 2 * MARGIN_PX) / span;
    var project = function (value) {
      return [MARGIN_PX + (value[0] - x0) * scale,
        ctx.canvas.height - MARGIN_PX - (value[1] - y0) * scale];
    };
    ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);
    drawBodyPath(ctx, shapes, "hand", "#38bdf8", project);
    drawBodyPath(ctx, shapes, "axle", "#f59e0b", project);
    var switches = [];
    if (result.turnaround) switches.push(drawSwitch(ctx, result, axleRadius, project, scale));
    var last = shapes[shapes.length - 1];
    drawAxleAndString(ctx, last, false, project, scale);
    drawDot(ctx, project(last.hand), "#38bdf8", HAND_DOT_PX);
    drawDot(ctx, project(last.axle), "#f59e0b", AXLE_DOT_PX);
    return { scale: scale, wrap_switches: switches };
  }

  return { renderAxle: renderAxle, SIDE_COLORS: SIDE_COLORS };
});
