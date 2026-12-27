# WT2DCS

[English](README.md)

把战争雷霆的飞机涂装转换成 DCS World 涂装。把涂装文件夹或 ZIP 拖进窗口，程序会自动找到对应的飞机，对齐两边的 3D 模型，把涂装搬过去，再检查、修复并装进 DCS。

> **我只提供这个工具**，不提供任何涂装。如果需要转换涂装，请先申请并获得涂装作者本人的许可。分享转换后的涂装也一样。

![WT2DCS 窗口](docs/window-zh.png)

## 下载

在 [Releases](../../releases/latest) 下载 `WT2DCS-…-windows-x64.zip`，解压到任意硬盘（不要放进游戏文件夹），打开 `wt2dcs.exe`。需要的东西都在压缩包里，包括 206 MB 的补图模型，不用再下载。

需要：

- 64 位 Windows 10 或 11，带 [WebView2](https://developer.microsoft.com/microsoft-edge/webview2/)（Windows 11 自带）
- 同一台电脑上装有战争雷霆和 DCS World。程序只读取两个游戏的安装文件夹，不会改动它们。
- 保存位置要有 5 GB 可用空间；自动安装时，`Saved Games` 所在的硬盘也要有 5 GB
- 支持 DirectX 12 或 Vulkan 的显卡。没有也能用处理器转换，只是更慢。

程序没有数字签名，第一次打开时 Windows 可能会弹出警告。

## 使用

1. 第一次打开时，确认两个游戏的文件夹，再选转换文件的保存位置。默认是程序旁边的 `data` 文件夹，以后也能在设置里改。
2. 把一个或多个涂装拖进窗口。也可以转换战雷自带的涂装。
3. 转好的涂装还会复制到 `Saved Games\DCS\Liveries`，因为 DCS 只读这个文件夹。想先看文件的话，可以在设置里关掉自动安装。

F-86F 这样的小飞机约 1 分钟，F-14B 这样的大飞机约 6 到 8 分钟。内存最高约 2.6 GB。

## 支持的机型和已知瑕疵

DCS 里要装有对应的飞机，运行 `wt2dcs list` 可以看到本机能用的机型。F-15EX 和 Su-35S 需要先装对应的 DCS 模组（F-15EX V3、Su-35 EFM）。

瑕疵来自 111 个转好的涂装，用渲染图和战雷逐个对比得出。大多数机型只查过一个涂装；查得多的是 F-15C 和 F-15EX（各 11 个）、Su-27（10 个）、J-11A（9 个）、F-16C 和 Su-33（各 4 个）、F/A-18C（2 个）。"–"表示没有发现 20 平方厘米以上的错误，更小的仍可能有，换一个涂装也可能出现新的瑕疵。

### 喷气机

| DCS 飞机 | 可用的战雷涂装 | 已知瑕疵 |
| --- | --- | --- |
| A-10A | A-10A Late, Early | 一侧副翼处图案错开一小段；右前机身下部有一小块杂色 |
| A-10C | A-10C, A-10A Late | – |
| A-10C II | A-10C | 两个内侧挂架的底面保留 DCS 原来的金属色 |
| AJS 37 | AJS37, AJ37 | 机翼挂架的安装条保持白色 |
| AV-8B N/A | AV-8B (NA), AV-8B Plus | – |
| F-4E | F-4E | 右进气口和机头的小开口填色不同；尾部下方有一条偏深 |
| F-5E, F-5E（FC） | F-5E, F-5E (AIDC) | – |
| F-14A-135-GR, Early, F-14A-95-GR | F-14A Early, F-14A IRIAF | 机翼下方前缘缝翼缝隙里的彩色条缺失；135-GR 的机身与喷口交界处不同 |
| F-14B, F-14B(U) | F-14B | 垂尾顶部整流罩颜色斑驳；翼根处颜色偏几厘米；背脊两侧有深色沟槽 |
| F-15C | F-15C MSIP II, F-15J, F-15C GE | 机腹热焰弹盖板变成单色或格子；机头和尾撑的灯条、翼尖边缘左右共用贴图，有一侧颜色可能不对 |
| F-15E | F-15E | – |
| F-15EX （模组） | F-15EX, F-15I, F-15E | 热焰弹盖板同 F-15C；尾撑末端和座舱后格栅旁颜色不同 |
| F-16C bl.50 | F-16C Block 50 | 进气口上方的分色线偏几厘米；热焰弹发射器格栅和尾部一条窄边不同 |
| F/A-18C | F/A-18C Late, Early | 翼尖导轨用机身主色，不是涂装里的颜色；襟翼和减速板处有细线 |
| F-86F, F-86F（FC） | F-86F-35, F-86F-40, F-86F-2 | – |
| F-100D | F-100D | 翼根下方两个舱口边缘偏亮，应为深色 |
| F-104G | F-104G, F-104S, F-104J | – |
| J-11A | J-11A, Su-27, J-11, Su-33 | 两侧进气道旁的整流罩共用贴图，颜色只能一样；左翼根下的圆形盖板颜色可能不对；机背热焰弹发射器不同 |
| JF-17 | JF-17 | – |
| L-39C, L-39ZA | L-39ZA | – |
| M-2000C | Mirage 2000C-S5, C-S4 | 垂尾顶部整流罩处分色线偏几厘米 |
| MiG-15bis, MiG-15bis（FC） | MiG-15bis, MiG-15bis ISh | – |
| MiG-19P | MiG-19PT, MiG-19S | – |
| MiG-21bis | MiG-21bis, MiG-21bis-SAU | 机头进气口内圈是机身色，应为深灰；喷口处有一块偏亮 |
| MiG-29A, MiG-29G, MiG-29 Fulcrum | MiG-29 (9-12), MiG-29G | – |
| MiG-29S | MiG-29 (9-13) | 发动机喷口处有一圈金属本色和深色边 |
| Mirage F1BE, CE, EE, C, C-200 | Mirage F1C, F1C-200, F1CT | – |
| Su-25 | Su-25 | – |
| Su-25T | Su-25T | 垂尾根部的热焰弹发射管错位 |
| Su-27 | Su-27, J-11, J-11A, Su-27SM, Su-33 | 进气道旁整流罩和圆形盖板同 J-11A；机背一个圆形盖板颜色可能不对 |
| Su-33 | Su-33, J-15T | 机背热焰弹发射器会切到图案；机翼折叠处和喷口前有小块杂色 |
| Su-35S （模组） | Su-35S | 尾部侧面有一块深色三角；机头一处红色标记残缺 |

### 直升机

| DCS 飞机 | 可用的战雷涂装 | 已知瑕疵 |
| --- | --- | --- |
| AH-64D | AH-64E, AH-64D | – |
| Ka-50 | Ka-50 | 短翼颜色偏浅；尾部小翼片偏黑，应为红色 |
| Ka-50 III | Ka-50 | 旋翼后方的通风口和短翼底面不同 |
| Mi-8MTV2 | Mi-8TV, Mi-8AMTSh | – |
| Mi-24P | Mi-24P, Mi-24V | 旋翼保留 DCS 原来的涂装 |
| OH-58D | OH-58D | – |
| SA342M, L, Minigun, Mistral | SA 342M | 发动机旁的警告标识被截断（M、L、Minigun）；滑橇保留 DCS 的棕色（Minigun、Mistral） |
| UH-1H | UH-1D | – |

### 螺旋桨飞机

| DCS 飞机 | 可用的战雷涂装 | 已知瑕疵 |
| --- | --- | --- |
| Bf 109 K-4 | Bf 109 K-4 | 机头下方一处格栅被涂掉；螺旋桨保留 DCS 的深绿色 |
| F4U-1D, F4U-1D CW | F4U-1D, F4U-1A, Corsair F Mk II | 两侧机翼下方各有一处深色开口被涂掉 |
| Fw 190 A-8 | Fw 190 A-8 | – |
| Fw 190 D-9 | Fw 190 D-9 | 襟翼边的深色缝隙缺失 |
| I-16 | I-16 Type 28, Type 24 | 螺旋桨保留 DCS 原来的涂装 |
| La-7 | La-7, La-7B-20 | – |
| Mosquito FB Mk VI | Mosquito FB Mk VI | – |
| P-47D-30 | P-47D-28, P-47D | – |
| P-51D-25, P-51D-30, TF-51D | P-51D-20, P-51D-5 | – |
| Spitfire LF Mk IX, CW | Spitfire Mk IXc, LF Mk IXc CW | – |

战雷里没有这些飞机，所以无法转换：MB-339、C-101、Yak-52、CH-47F、C-130J、Christen Eagle II。

## 所有机型都有的限制

- 两个游戏的 3D 模型不一样，形状不同的地方，涂装可能略有偏差。
- DCS 有时让几个位置共用同一块贴图，例如左右翼尖。战雷涂装在这些位置颜色不同时，只能对上一边。
- 目前只在渲染图里检查过，还没有进游戏逐个确认。请在 DCS 里看一下效果，有问题请[反馈](../../issues)。

## 命令行和编译

见[英文说明](README.md#command-line)。

## 许可证

[GPL-3.0-only](LICENSE)，其他组件见 [THIRD_PARTY.md](THIRD_PARTY.md)。这是爱好者项目，与 Gaijin Entertainment 和 Eagle Dynamics 无关。War Thunder 和 DCS World 是各自所有者的商标。
