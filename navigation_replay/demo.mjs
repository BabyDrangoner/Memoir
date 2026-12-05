// Original, hand-drawn examples. Neither the plans nor the paths are Matterport data.
// Floor plans use local metres (x, y). Viewpoints add height as the third coordinate.
// The graph describes available links. The ordered steps describe a single traversal.
function rectangle(x0, y0, x1, y1) {
  return { polygon: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]] };
}

function room(label, x0, y0, x1, y1) {
  return { label, ...rectangle(x0, y0, x1, y1) };
}

function layout(id, scene, floor, rooms, fixtures, wallLines, viewpoints, links) {
  const nodes = viewpoints.map(([id, x, y, label]) => ({
    id, position: [x, y, 0], label,
  }));
  const walls = wallLines.flatMap(points =>
    points.slice(1).map((point, i) => [points[i], point])
  );
  return {
    scan: id, scene, floor,
    floorplan: { rooms, walls, fixtures },
    graph: { nodes, edges: links },
  };
}

const apartment = layout(
  'demo-west-apartment', '西翼公寓', '1F',
  [
    room('玄关', 0, 1, 4, 5), room('客厅', 4, 0, 13, 5),
    room('厨房', 13, 1, 19, 5), room('走廊', 0, 5, 19, 7),
    room('卧室', 0, 7, 6, 11), room('餐厅', 6, 7, 12, 12),
    room('书房', 12, 7, 19, 11),
  ],
  [
    // Entry bench; living room sofa, cushions, and side table.
    rectangle(0.2, 2.8, 0.7, 4.6),
    rectangle(6.2, 0.4, 9.7, 1.6), rectangle(6.45, 0.7, 7.91, 1.48),
    rectangle(7.99, 0.7, 9.45, 1.48), rectangle(10.05, 0.6, 10.8, 1.35),
    // Double bed with pillows and a low bedside cabinet.
    rectangle(3.25, 8.25, 5.55, 10.8), rectangle(3.42, 10.02, 4.34, 10.57),
    rectangle(4.46, 10.02, 5.38, 10.57), rectangle(2.5, 10.13, 3.13, 10.77),
    // Dining table, chairs, writing desk, and bookcase.
    rectangle(7.6, 10, 9.8, 11.1), rectangle(7.9, 9.57, 8.45, 10),
    rectangle(8.96, 9.57, 9.51, 10), rectangle(7.9, 11.1, 8.45, 11.53),
    rectangle(8.96, 11.1, 9.51, 11.53), rectangle(16.35, 9.95, 18.65, 10.72),
    rectangle(16.65, 9.42, 17.2, 9.95), rectangle(12.24, 8.1, 12.69, 10.64),
    // L-shaped kitchen counter with sink and cooktop.
    { polygon: [[13.25, 1.18], [18.8, 1.18], [18.8, 4.7], [18.12, 4.7],
      [18.12, 1.82], [13.25, 1.82]] },
    rectangle(14.28, 1.28, 15.08, 1.7), rectangle(18.2, 3.02, 18.71, 3.71),
  ],
  [
    // Stepped exterior and the openings connecting each room to the corridor.
    [[0, 1], [4, 1], [4, 0], [13, 0], [13, 1], [19, 1], [19, 11],
      [12, 11], [12, 12], [6, 12], [6, 11], [0, 11], [0, 1]],
    [[4, 1], [4, 1.6]], [[4, 3.1], [4, 5]],
    [[13, 1], [13, 5]], [[6, 7], [6, 11]], [[12, 7], [12, 11]],
    [[0, 5], [1.1, 5]], [[2.8, 5], [8.1, 5]],
    [[9.9, 5], [15.3, 5]], [[17, 5], [19, 5]],
    [[0, 7], [1.1, 7]], [[2.8, 7], [8.1, 7]],
    [[9.9, 7], [14.3, 7]], [[16.1, 7], [19, 7]],
  ],
  [
    ['a01', 1.2, 2.3, '玄关入口'], ['a02', 3.2, 2.3, '玄关内侧'],
    ['a03', 5.4, 2.3, '客厅门边'], ['a04', 8.1, 2.7, '沙发旁'],
    ['a05', 9, 4.4, '客厅出口'], ['a06', 9, 6, '走廊中段'],
    ['a07', 12.2, 6, '走廊东段'], ['a08', 15.2, 6, '书房门外'],
    ['a09', 15.2, 8.2, '书房入口'], ['a10', 17.5, 9.4, '窗前书桌'],
    ['a11', 2, 6, '走廊西端'], ['a12', 2, 9.5, '卧室窗边'],
    ['a13', 9, 8.7, '餐厅门口'], ['a14', 10.6, 10.5, '餐桌旁'],
    ['a15', 16.2, 6, '厨房门外'], ['a16', 16.2, 4, '厨房入口'],
    ['a17', 17.6, 2.1, '料理台旁'],
  ],
  [
    ['a01', 'a02'], ['a02', 'a03'], ['a03', 'a04'], ['a04', 'a05'],
    ['a05', 'a06'], ['a06', 'a07'], ['a07', 'a08'], ['a08', 'a09'],
    ['a09', 'a10'], ['a01', 'a11'], ['a11', 'a12'], ['a11', 'a06'],
    ['a06', 'a13'], ['a13', 'a14'], ['a08', 'a15'], ['a15', 'a16'],
    ['a16', 'a17'],
  ],
);

const gallery = layout(
  'demo-riverside-gallery', '河畔展馆', '1F',
  [
    room('门厅', 0, 0, 5, 6), room('中庭', 5, 0, 12, 6),
    room('阅览室', 12, 1, 18, 6), room('前展厅', 0, 6, 5, 10),
    room('西展厅', 5, 6, 10, 11), room('东展厅', 10, 6, 15, 11),
    room('楼梯间', 15, 6, 18, 10),
  ],
  [
    // Front desk, atrium benches and reading tables along the north wall.
    rectangle(2.55, 0.2, 4.7, 0.97), rectangle(5.55, 0.45, 7.7, 1.05),
    rectangle(8.7, 0.45, 10.85, 1.05), rectangle(14.7, 4.52, 17.6, 5.43),
    rectangle(15.05, 4.07, 15.58, 4.52), rectangle(16.72, 4.07, 17.25, 4.52),
    // Exhibit plinths in the three adjoining display rooms.
    rectangle(0.65, 8.78, 1.63, 9.53), rectangle(5.62, 9.4, 8.05, 10.16),
    { polygon: [[12.08, 9.65], [12.61, 9.12], [13.14, 9.65], [12.61, 10.18]] },
    // Individual stair treads and the upper landing.
    ...Array.from({ length: 7 }, (_, i) =>
      rectangle(16.45, 6.35 + i * 0.36, 17.72, 6.35 + (i + 1) * 0.36)),
    rectangle(16.45, 8.87, 17.72, 9.63),
  ],
  [
    [[0, 0], [12, 0], [12, 1], [18, 1], [18, 10], [15, 10], [15, 11],
      [5, 11], [5, 10], [0, 10], [0, 0]],
    [[5, 0], [5, 2]], [[5, 4], [5, 7.8]], [[5, 9.2], [5, 10]],
    [[12, 1], [12, 2.3]], [[12, 3.9], [12, 6]],
    [[0, 6], [1.2, 6]], [[2.8, 6], [7, 6]],
    [[8.6, 6], [12.5, 6]], [[14.1, 6], [18, 6]],
    [[10, 6], [10, 7.8]], [[10, 9.2], [10, 11]],
    [[15, 6], [15, 7.75]], [[15, 9.05], [15, 10]],
  ],
  [
    ['g01', 1.4, 1.2, '门厅入口'], ['g02', 3.7, 2.9, '门厅内侧'],
    ['g03', 6, 3, '中庭西侧'], ['g04', 7.8, 4.4, '中庭中央'],
    ['g05', 7.8, 6.9, '西展厅门边'], ['g06', 7.4, 8.6, '西展厅展台'],
    ['g07', 11, 8.5, '展厅连接处'], ['g08', 13.3, 8.1, '东侧展台'],
    ['g09', 13.3, 5, '阅览室北侧'], ['g10', 15.7, 3.6, '阅览桌旁'],
    ['g11', 16.9, 2.1, '阅览室窗边'], ['g12', 10.6, 3, '中庭东侧'],
    ['g13', 13.3, 3, '阅览室西门'], ['g14', 2, 6.8, '前展厅入口'],
    ['g15', 2.9, 8.5, '前展厅展台'],
  ],
  [
    ['g01', 'g02'], ['g02', 'g03'], ['g03', 'g04'], ['g04', 'g05'],
    ['g05', 'g06'], ['g06', 'g07'], ['g07', 'g08'], ['g08', 'g09'],
    ['g09', 'g10'], ['g10', 'g11'], ['g04', 'g12'], ['g12', 'g13'],
    ['g13', 'g10'], ['g01', 'g14'], ['g14', 'g15'], ['g15', 'g06'],
  ],
);

function episode(scene, split, id, title, instruction, reference, path = reference) {
  const steps = path.map(viewpoint => {
    const { position, label } = scene.graph.nodes.find(node => node.id === viewpoint);
    return { viewpoint, position, label };
  });
  return { ...scene, split, id, title, instruction, steps, reference, source: 'synthetic' };
}

export const demoEpisodes = [
  episode(apartment, 'val_seen', 'demo-seen-01', '从玄关到书房',
    '穿过客厅，进入走廊后右转。走进左侧书房，在窗前的书桌旁停下。',
    ['a01', 'a02', 'a03', 'a04', 'a05', 'a06', 'a07', 'a08', 'a09', 'a10']),
  episode(apartment, 'val_seen', 'demo-seen-02', '从餐桌到厨房',
    '离开餐桌，走到走廊尽头，进入右手边的厨房，在料理台旁停下。',
    ['a14', 'a13', 'a06', 'a07', 'a08', 'a15', 'a16', 'a17'],
    ['a14', 'a13', 'a06', 'a07', 'a08', 'a09', 'a10']),
  episode(gallery, 'val_unseen', 'demo-unseen-01', '穿过展厅到阅览室',
    '从门厅进入中庭，穿过西展厅和东展厅，再走到阅览室的窗边。',
    ['g01', 'g02', 'g03', 'g04', 'g05', 'g06', 'g07', 'g08', 'g09', 'g10', 'g11']),
  episode(gallery, 'val_unseen', 'demo-unseen-02', '参观展台后返回中庭',
    '从中庭前往西展厅，看过展台后沿原路折返，在中庭中央停下。',
    ['g03', 'g04', 'g05', 'g06', 'g05', 'g04']),
];
