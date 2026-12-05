# Memoir 导航回放

在浏览器中逐帧查看一条 IR2R 预测轨迹。地图、视点列表和时间轴共享同一个播放位置。一帧对应一次视点访问，多跳动作内的中间视点和折返都会保留。末视点是记录结束的位置。

## 打开回放

在仓库根目录运行以下命令，打开 <http://127.0.0.1:8765/>。使用 Python 3 标准库即可启动。首页提供四条合成示例，公寓和展馆的平面图、设施和指令均为本模块绘制或编写。

```sh
python3 navigation_replay/serve.py
```

点击「导入数据」，选择预测 JSON。可以同时选两个验证集，每个验证集选择一个预测版本。文件名含 `val_seen` 或 `val_unseen` 时自动归类。其他文件名使用导入窗口指定的验证集。再次导入某个 split 会替换该 split 的记录。浏览器内的导入状态随页面刷新清除。

- 完整结果 `val_seen.json`、`val_unseen.json` 的轨迹位于 `results[tour][round][robot].path`。选择器显示 tour、轮次和机器人，重复的指令 ID 仍能独立回放。
- 提交结果 `submit_val_*.json` 和 `detail_val_*.json` 为列表，轨迹位于每条记录的 `trajectory`。
- 同时或随后导入对应的 `<scan>_connectivity.json`，即可按 Matterport 的 XY 坐标显示场景连接图。只有视点 ID 时，界面显示「视点示意图」。XY 投影会叠加不同高度上的位置。

空格播放或暂停，左右方向键逐帧移动。点击列表、拖动进度条可跳帧。地图支持拖动、缩放和适应画布。

## 读取已有预测目录

把下面的路径换成已有的实验产物目录。仅 `--pred-dir` 为打开归档所必需，其他两个目录分别补充几何和原始语言指令。

```sh
python3 navigation_replay/serve.py \
  --pred-dir /path/to/run/preds \
  --connectivity-dir /path/to/connectivity \
  --annotations-dir /path/to/annotations
```

可直接进入 [val_seen](http://127.0.0.1:8765/?source=archive&split=val_seen) 或 [val_unseen](http://127.0.0.1:8765/?source=archive&split=val_unseen)。服务按所选 split 加载预测和指令，再按所选 scan 加载连接图。同一目录有多个预测版本时，读取顺序为完整结果、detail、submit。指令通过 `R2R_<split>_enc.json` 或 `R2R_<split>.json` 中的 `path_id` 和指令下标匹配。每个场景的位姿与连边在浏览器中共享。

## 扩展模型与面板

`models.mjs` 注册可选模型的导入适配器。新增一项 `{ id, label, decode }`，浏览器就会显示模型选择器。适配器实现 `decode(payload, { split, filename })`，返回以下格式的 episode 列表。

```js
[{
  id: 'example_0',
  split: 'val_seen',
  scan: 'example-scan',
  instruction: '穿过走廊，在门前停下。',
  steps: [
    { viewpoint: 'a', position: [0, 0, 1.6], segment: 0 },
    { viewpoint: 'b', position: [1, 0, 1.6], segment: 1 },
  ],
}]
```

每条记录需要 `id`、`split`、`scan` 和至少一个含 `viewpoint` 的步骤。`instruction`、三维 `position` 和动作段序号 `segment` 均可省略。`adapter.mjs` 实现 Memoir 的转换，`map.mjs` 负责绘图，`playback.mjs` 负责时钟与步进。新增面板可以在加载入口订阅 `document` 上的 `replay:frame` 事件，通过 `event.detail` 取得当前的 `episode`、帧下标 `index`、`step` 和播放状态 `playing`。区分回访时使用帧下标。

## 验证

在仓库根目录运行。JavaScript 测试使用 Node.js 22 或以上版本。

```sh
node --test navigation_replay/tests/*.test.mjs
python3 -B -m unittest discover -s navigation_replay/tests
```
