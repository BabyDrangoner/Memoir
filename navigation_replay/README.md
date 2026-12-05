# Memoir 导航回放

在浏览器中逐帧查看一条 IR2R 预测轨迹。地图、视点列表和时间轴共享同一个播放位置。一帧对应一次视点访问，多跳动作内的中间视点和折返都会保留。末视点是记录结束的位置。

## 打开回放

在仓库根目录运行以下命令，打开 <http://127.0.0.1:8765/>。使用 Python 3 标准库即可启动。已配置本机预测目录时，首页优先打开真实归档。未配置时显示四条合成示例，公寓和展馆的平面图、设施和指令均为本模块绘制或编写。

```sh
python3 navigation_replay/serve.py
```

点击「导入数据」，选择预测 JSON。可以同时选两个验证集，每个验证集选择一个预测版本。文件名含 `val_seen` 或 `val_unseen` 时自动归类。其他文件名使用导入窗口指定的验证集。再次导入某个 split 会替换该 split 的记录。浏览器内的导入状态随页面刷新清除。

- 完整结果 `val_seen.json`、`val_unseen.json` 的轨迹位于 `results[tour][round][robot].path`。选择器显示 tour、轮次和机器人，重复的指令 ID 仍能独立回放。
- 提交结果 `submit_val_*.json` 和 `detail_val_*.json` 为列表，轨迹位于每条记录的 `trajectory`。
- 同时或随后导入对应的 `<scan>_connectivity.json`，即可按 Matterport 的 XY 坐标显示场景连接图。只有视点 ID 时，界面显示「视点示意图」。未提供楼层配准时，XY 投影会叠加不同高度上的位置。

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

## 俯视格局与到达判定

从 [WAY 作者的数据页](https://meerahahn.github.io/way/data)下载 `floorplans.zip` 并在仓库外解压。在上面的服务启动命令中添加 `--floorplans-dir /path/to/floorplans`。此目录应包含 `allScans_Node2pix.json` 和 `floor_0/` 等楼层目录。服务按当前场景提供配准数据，浏览器按显示的楼层加载底图。

本次验证的 WAY v1.0 包 SHA-256 为 `455cf5bdae22f974113fc5d7a6c98301d0e49903966518eebba4eea29f83ab0f`。step 6768、seed 0 的完整归档中，实际与参考路线均有完整底图配准的记录为 val_seen 1,012/1,018、val_unseen 2,594/2,594。6 条 seen 记录经过数据包缺图的楼层，使用推绘示意。

楼层底图显示俯视房屋格局。实际路线、标注参考路线、起点、停点和目标统一使用 WAY 的视点像素坐标和楼层编号。切换楼层可以查看楼上或楼下的目标；选择「随轨迹切层」后，播放时跟随当前视点。跨层处断开路线。参考线与实际线重合时并排绘制。缺少底图时，界面标明数据来源，以连通图推绘可通行区域；仅有视点 ID 时提供拓扑示意。

「最终停点」按 Memoir IR2R 的单条指令判定显示结果。以参考路径最后一个视点作为目标，按场景图中边的三维长度计算最短路径距离，严格小于 3 米计为到达。相同视点单独标为「停在目标视点」。「当前距目标」随回放更新；「停点距目标」始终取最终停点。缺少参考路径或不能确定距离时显示未知。

在验证集旁点击「仅失败」，轨迹下拉框会保留最终距离大于或等于 3 米的记录。缺少参考目标或连通距离的记录单独计为「无法判定」。切换验证集时沿用筛选，同一指令在不同 tour 中的回放分别判定。链接可添加 `filter=failed` 直接打开失败列表。

以下示例使用 step 6768、seed 0 的完整归档。链接中的 `frame` 从 1 起算。

- [655_0 最后一帧](http://127.0.0.1:8765/?source=archive&split=val_seen&episode=655_0&frame=7) 的停点与目标重合。
- [5969_2 最后一帧](http://127.0.0.1:8765/?source=archive&split=val_seen&episode=5969_2&frame=6) 的停点在层 0，目标在层 1，沿路径相距 2.84 米。
- [1119_1 最后一帧](http://127.0.0.1:8765/?source=archive&split=val_unseen&episode=1119_1&frame=7) 的停点距目标 3.22 米，超出成功范围。

## 可选实景扩展

在回放地址附加查询参数 `view=photo` 可启用实景扩展。地图与实景窗口共用同一帧。图像按 `scan` 和 `viewpoint` 精确匹配。全景支持拖动环视、复位和全屏。固定视角照片保留拍摄方向。当前视点缺少文件时，窗口会清空并显示所需的场景和视点 ID。

在「选择图像目录」中选取本地 `<scan>/matterport_skybox_images` 文件夹，或选取包含多个场景的 `scans`。直接选取名为 `matterport_skybox_images` 的文件夹时，文件会绑定到当前场景。图片由浏览器本地读取，刷新后可重新选择。

本地服务也可在启动时指定图像和可选的朝向数据。

```sh
python3 navigation_replay/serve.py \
  --pred-dir /path/to/run/preds \
  --connectivity-dir /path/to/connectivity \
  --annotations-dir /path/to/annotations \
  --scans-dir /path/to/v1/scans \
  --candidate-views /path/to/scanvp_candview_relangles.json \
  --views-dir /path/to/Matterport3DSimulator/webgl_imgs
```

| 来源 | 所需文件 | 回放表现 |
| --- | --- | --- |
| Matterport3D RGB 全景 | `<scan>/matterport_skybox_images/<viewpoint>_skybox0_sami.jpg` 至 `_skybox5_sami.jpg`，或一张 `<viewpoint>_skybox_small.jpg` 六面横拼图 | 按当前位置渲染可旋转的透视画面 |
| MatterSim 定向截图 | `<scan>_<viewpoint>_<heading>_<elevation>.png`，角度单位为弧度 | 显示该视点已有照片，视角固定 |

原始图像可从 [Matterport3D 项目](https://niessner.github.io/Matterport/)申请。模拟器附带少量[固定视角参考截图](https://github.com/peteanderson80/Matterport3DSimulator/tree/master/webgl_imgs)。代码仓库仅存回放代码和测试，图像保存在本地数据目录。

Memoir 归档利用起点标注和每次移动的候选视角重建相机方向。每个全景使用该视点连接图中的旋转矩阵。多跳动作途经点仅展示全景，末段可能含停止后的路径补记，其方向标为推算。没有朝向资料时可自由环视。

可通过查询参数 `episode` 和 `frame`（从 1 起算）打开指定帧。同一指令 ID 有多条记录时选择归档中的第一条。例如，step 6768、seed 0 的完整预测配合上述参考截图，可查看 [val_seen 轨迹 655_0 第 3 帧](http://127.0.0.1:8765/?source=archive&split=val_seen&episode=655_0&frame=3&view=photo) 和 [val_unseen 轨迹 3785_0 第 1 帧](http://127.0.0.1:8765/?source=archive&split=val_unseen&episode=3785_0&frame=1&view=photo)。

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
