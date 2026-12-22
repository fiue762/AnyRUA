# SkyDive task prompts · 操作任务示例

Paste **one sentence** into the cockpit task field. Replace the brackets with visible details that distinguish the target. Use the same language as the selected model. SkyDive supplies the camera image, coordinates and command grammar each turn.

把下表中的一句话填入 SkyDive 的任务栏。用画面中看得见的颜色、形状、标记或相对位置替换方括号。**先试接近动作**，确认选点准确后再尝试抓取。SkyDive 会提供画面、坐标系和指令格式。

| Goal | 中文 | English |
| --- | --- | --- |
| Approach only | 把张开的夹爪移到[带白色条纹的红罐]上表面中央的上方，然后停住，全程保持张开。 | Approach the center of the visible top of [the red can with a white stripe]. Keep the gripper open and stop above it. |
| Lift and hold | 夹起[黑碗]并保持悬空。 | Hold [the black bowl] above the table. |
| Grasp only | 握住[蓝色方块]，让它留在桌面上。 | Hold [the blue block] while it rests on the table. |
| Transfer | 把[蓝色方块]放进[空托盘]。 | Put [the blue block] in [the empty tray]. |

SkyDive supplies the SRL syntax and coordinate system in the system prompt. For goal-only trials, give no action sequence, step sizes, coordinates or example solutions. Keep manually issued commands in a separate session.

系统提示词会说明 SRL 语法与坐标系。只给目标的测试中，请勿附带动作顺序、步长、坐标或示范解法。手动操作请另开会话。
