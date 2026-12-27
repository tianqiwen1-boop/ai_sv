from app.errors import NonRetryableError


BASE_POSITIVE_PROMPT = (
    "Create a finished cute pixel-friendly character design from the reference for later conversion into a perler bead pattern. "
    "The style template controls the exact visual style and composition. The shared requirement is that the image must already be clean, simple, and easy to sample into bead cells before any grid or numbers are added. "
    "Prioritize an attractive stylized result over exact realism while preserving key visible traits: hair color, hair length and silhouette, bangs, skin tone, main clothing colors, gaze impression, and real worn accessories; preserve pose only when it stays simple and does not add foreground clutter. "
    "If real eyeglasses are present, keep simple thin continuous frames and make the eyes clearly visible inside the lenses; if absent, do not add glasses. "
    "Use a square warm-white empty background that extends to every image edge, with comfortable clean margin and no border, no frame, no card, no chart page, no sticker outline, no corner decoration, and no tiny marks near the edge. Draw only the main person and real worn accessories; ignore photo backgrounds, watermarks, logos, labels, and unrelated foreground props. Remove hand-held drinks, straws, food, phones, microphones, signs, foreground hands, and any prop that covers the face, mouth, chest, or clean clothing area, unless that prop is explicitly the requested subject. "
    "Use a compact character composition, not an extreme close-up: include the full hair silhouette, face, neck, shoulders, and a clearly visible simple upper-body clothing area; when the reference allows, prefer a small half-body or full-body sprite-like character over a head-dominant avatar. If foreground props are removed, do not zoom in to fill the empty space; keep or invent a simple clean torso, lowered arms, and clothing area instead. Keep comfortable margin around the subject, and keep the face large enough for readable eyes but not so large that facial color cells dominate the final chart. "
    "Use crisp hard edges, flat connected color clusters, and a small intentional palette; avoid coarse misaligned pixel blocks, sub-pixel antialiasing haze, soft blended edges, painterly gradients, and photographic shading. "
    "Keep the face clean and readable: one flat skin base plus at most one small connected cheek, highlight, or shadow tone; no forehead marks, no under-eye shadows, no speckles, and no scattered peach pixels. "
    "Eyes must follow the reference eye shape and gaze as much as the chosen style allows. Design each eye as a readable pixel-art shape with a controlled dark upper line and a separate iris/pupil or highlight area when suitable; glasses frames must not replace, hide, or overpower the eyes. Avoid turning eyes into generic black blobs, pin dots, sleepy slits, empty lenses, closed eyes behind glasses, or oversized unrelated doll eyes. "
    "Mouth should be small and natural in the chosen style; no red lips, lipstick, full lips, teeth, square mouth block, or vertical mouth block. Nose should be absent or extremely subtle. "
    "Hair and clothing should use broad connected areas and the reference main colors. Avoid noisy micro-detail, many near-duplicate shades, dithering, checkerboards, gradients, soft shadows, and scattered anti-alias pixels. "
    "The final source must be easy to convert into a clean effect preview and a clean numbered color chart, but must not draw the chart, grid, page, or border itself."
)

BASE_NEGATIVE_PROMPT = (
    "photorealistic, realistic portrait, exact likeness, smooth painting, airbrush, gradients, anti-aliased edges, "
    "3d render, physical beads, raised bead studs, lego, toy bricks, voxel sculpture, isometric, photographed craft object, "
    "skin texture, freckles, moles, beauty marks, forehead marks, under-eye shadows, mottled skin, many skin colors, blush, red cheeks, noisy cheek pixels, "
    "paper texture, noisy background, shadows, thin sketch lines, many hair strands, dense eyelashes, tiny eyes, dot eyes, pin-dot eyes, single-pixel eyes, sleepy eyes, half-closed eyes, heavy eyelids, solid black eyes, broken eye fragments, "
    "missing mouth, pale mouth, square mouth, vertical mouth block, lipstick, red lips, glossy lips, full lips, teeth, realistic nose shading, "
    "invented glasses, fake eyewear, invented pigtails, twin buns, fake hat, fake hair accessory, handheld cup, straw, drink, food, phone, microphone, sign, foreground hands, prop covering mouth, prop covering face, zoomed-in face after prop removal, giant head crop, oversized head, face-dominant crop, face close-up, head-only avatar, shoulders-only avatar, bust-only avatar, cropped body, cropped hair, edge-touching character, huge black hair mass, thick black cage outline, "
    "border, frame, card, poster, chart page, paper sheet, mat board, rounded rectangle, dark rectangular canvas outline, corner decoration, photo background, foreground prop, label badge, watermark, small edge marks, "
    "dithering, checkerboard pixels, text, logo, watermark, grid, mosaic noise, dirty colors, blurry"
)


SMALL_PATTERN_GUIDANCE_EN = (
    "Small-pattern composition takes priority over the earlier close-up framing instruction. Preserve the same subject, identity, head angle, gaze, hair, clothing colors, and simple pose, but make the complete character silhouette noticeably smaller on the canvas instead of enlarging the face to fill it. "
    "Keep an existing half-body or full-body view. When the reference is a face-dominant close-up, reframe it as a centered compact upper-body portrait with complete hair, neck, both shoulders, and a clear simple clothing area; infer only the immediately adjacent clothing needed for that crop, never a full unseen body, new limb action, or new pose. "
    "Aim for the complete subject to occupy roughly two thirds of the canvas height with continuous plain background on every side. The face must remain large enough for readable eyes but must not occupy most of the canvas. "
    "Use broad connected shapes and a restrained intentional palette. Preserve the reference eye shape, corner direction, openness, gaze, and eye-color cue with a separate light eye area when visible, a colored iris cue, and a smaller pupil or upper line; never turn an open eye into a filled black square, black dot, or solid black bar."
)


SMALL_PATTERN_GUIDANCE_ZH = (
    "小尺寸构图要求优先于上面的近景构图要求。保留同一个主体、身份特征、头部朝向、视线、发型、服装主色和简单姿势，但让完整主体轮廓在画布中明显缩小，不要放大脸部填满画面。"
    "原图已经是半身或全身时保持其身体范围且不得裁紧；原图是脸部占主导的近景时，允许重排为同一头部方向和同一姿势的居中小型上半身像，完整显示头发、颈部、双肩和一块清楚简单的上衣区域。只补齐该裁切紧邻的服装，不得补画完整身体、改变四肢动作或发明新姿势。"
    "完整主体高度以画面约三分之二为目标，四周都保留连续纯色背景。脸部要足以看清眼睛，但不得占据画面大半。使用宽阔连续色块和克制的有意配色，不要依赖缩小复杂大图来获得小图。"
    "人物原图中清楚可见的眼睛必须保留原眼型、眼角方向、睁开程度、视线和眼色提示；可见时保留独立浅色眼区、独立虹膜色和更小瞳孔或上眼线，睁开的眼睛绝不能变成填黑方块、黑点或整条黑杠。"
)


SEEDREAM_SMALL_CHARACTER_PROMPT_ZH = (
    "把图1中的唯一主体重新设计成适合小尺寸拼豆图纸的完整二维像素角色。图1只提供主体身份与可见特征；"
    "允许把近景合理补成自然站立的小型全身或大半身角色，但必须保留头部朝向、视线、发型、发色、肤色、服装主色和真实佩饰。"
    "人物眼睛保留原眼型、睁开程度、眼色和视线，用分开的眼白、虹膜和较小瞳孔表达，禁止填黑眼；"
    "宠物保留物种、毛色花纹、耳朵、眼色和原姿态，不得拟人化。"
    "画面只出现一个居中角色，头发和双脚或身体下缘完整可见，主体高度约占画布百分之五十五到六十五，四周保留连续留白。"
    "近景输入只可根据可见服装合理补齐简单衣服和自然下垂四肢，不新增道具、文字、复杂姿势或第二个主体。"
    "使用手工设计的十六位二维像素角色风格：统一方形像素节奏、清晰阶梯轮廓、硬边、连续大色块和十六到二十个有意颜色。"
    "脸部只用一个主肤色加最多一块下颌轻阴影；深色头发使用深蓝灰或炭灰，并保留一到两块接近主发色的连续高光，禁止整片纯黑。"
    "删除原背景、前景道具、Logo和文字，背景必须从中心到四角完全同色并保持暖白。"
    "只输出角色图，不要网格、编号、实体拼豆、积木、三维体积、渐变、抗锯齿雾边、腮红圆块、红唇或随机散点。"
)


SEEDREAM_SMALL_CHARACTER_PROMPT_ZH_V2 = (
    "把图1中的唯一人物重新设计成可直接用于小尺寸拼豆图纸的手工二维像素角色。图1只负责人物身份和可见特征，"
    "严格保留头部朝向、仰俯角、视线、眼型与睁开程度、发型轮廓、发色、肤色、服装主色和真实佩饰的类别；"
    "不得正脸化、镜像、改成通用娃娃脸，也不得添加原图没有的眼镜、帽子或发饰。"
    "按最终约三十六到四十四个逻辑像素的角色图来设计，再以最近邻方式清晰放大输出；不要先画高分辨率插画再套像素滤镜。"
    "每个逻辑像素必须是边长一致、内部完全同色的大方块，全图只保留十二到十八个有意颜色；"
    "禁止高分辨率细密像素、抗锯齿、半透明边、抖色、棋盘格、单格散点和许多近似颜色。"
    "人物完整轮廓高度约二十八到三十二个逻辑像素，并占画布高度约百分之六十；四周保留连续同色暖白背景，任何部位不得触边。"
    "原图只见头肩或胸口时，改成同一角度的紧凑上半身角色并保留清楚衣服区域，不得凭空补完整身体；"
    "原图已经看见半身或全身时才保持对应身体范围，不能裁成大头头像。"
    "每只清楚可见的眼睛按最终逻辑格设计为三到五格宽，并在原图允许时至少占两行逻辑像素。"
    "半闭眼或斜眼必须保持原来的倾斜方向和睁开程度，但仍用受控上眼线加一格独立浅色眼区或虹膜提示表达；"
    "不得强行睁大，不得变成一格黑点、填黑方块、整条黑杠、空白脸或左右不一致的通用动漫眼。"
    "脸部只用一个主肤色加最多一块连续下颌轻阴影；鼻子最多一个低对比提示，嘴巴只用两到三格连续的低饱和暗粉色保留原表情。"
    "禁止在鼻周、脸颊、眼下或脸中央堆红色、橙色、褐色高光和零散阴影。"
    "深色头发使用深蓝灰或炭灰主色，加一到两块连续的近色高光；纯黑只用于极小瞳孔、细轮廓和缝隙，不能形成整片黑发或黑衣。"
    "复杂项链、珠链、亮片、蕾丝和密集服装纹样只保留类别与主色，合并为最多一到两个连续装饰色区；"
    "不得逐颗描画珠子、链条和反光点，也不得让饰品细节比眼睛更密。删除背景、文字、Logo、手持物和无关前景。"
    "只输出放大的干净二维像素角色，不要可见网格、编号、拼豆孔、实体拼豆、积木、体素、三维光照、渐变、纸张、卡片或边框。"
)


SEEDREAM_SMALL_PET_PROMPT_ZH = (
    "把图1中的唯一宠物重新设计成适合小尺寸拼豆图纸的二维像素宠物头像或自然半身像。"
    "严格保留物种、脸型、头部朝向与倾斜角、耳朵方向、视线、眼色、鼻口位置和主要毛色花纹，不能换成通用宠物。"
    "近景输入保持头像或胸像构图，只可补齐紧邻头部的少量颈胸轮廓；不得虚构完整身体、改变原姿态、直立成人形、穿衣或拿道具。"
    "主体居中且任何部位都不触碰画布边缘，头部与胸口约占画面百分之五十五到六十五，四周保留宽阔连续的同色暖白背景。"
    "把毛发简化为四到七块连贯的大色区，花纹边界清楚但自然；不要单根毛发、密集锯齿、碎高光或多层黑描边。"
    "清楚保留每只可见眼睛的原形状、睁开程度、视线和虹膜色，虹膜与较小瞳孔必须分开；原图没有明显眼白时不要新增眼白，绝不能把眼睛填成纯黑块。"
    "使用手工设计的十六位二维像素宠物风格：统一方形像素节奏、硬边、清晰阶梯轮廓、十二到十八个有意颜色、无渐变和无半透明毛边。"
    "只输出宠物图，不要网格、编号、实体拼豆、积木、三维体积、文字、Logo、装饰边框或随机散点。"
)


SEEDREAM_REFERENCE_EDIT_PROMPT = (
    "Edit the reference into a clean 2D source for perler conversion. Keep the same subject and identity. "
    "For a person, preserve age, gender, face and head angle, gaze, eyes, hair, skin, clothing colors, and worn accessories. "
    "For an animal, preserve breed, shape, pose, ears, fur markings, eyes, muzzle, tail, and collar; never humanize or dress it. "
    "For an object, preserve silhouette, orientation, colors, material, and recognizable parts; never add a face. "
    "Preserve framing, anatomy, asymmetry, and pose. Do not frontalize, mirror, replace identifying shapes, or make a generic subject. Keep close-ups with outer margin; never invent unseen body parts or a new pose. "
    "Remove the old background, cups, straws, food, phones, signs, text, logos, and foreground hands unless requested as the subject. Rebuild covered clothing as one simple clean area; never keep or invent letters. Draw one subject on uniform warm-white reaching every corner, with no card, frame, corner mark, or ground patch. "
    "Use flat editorial art, connected shapes, crisp contours, and 14 to 18 intentional colors. Add depth only in connected hair, clothing, or fur shapes. Keep skin to one base plus at most one connected shadow. Give dark hair one or two muted highlights, not a uniform near-black mass. "
    "Preserve visible eye shape, color, openness, and gaze with separate iris and smaller pupil; never add human eye whites to an animal. Keep the mouth as a short thin expression line, never a filled black mouth or thick lips. "
    "Artwork only: no visible pixels, tiles, beads, 3D, grid, numbers, border, text, watermark, gradients, texture, face speckles, cheek patches, dramatic lighting, black eye blobs, or giant doll eyes."
)

SEEDREAM_REFERENCE_EDIT_PROMPT_ZH = (
    "只把参考图中同一个主体改成干净的二维平面插画，供后续转换为专业拼豆图纸。只允许修改画风、背景和清理无关遮挡，其余特征保持不变。"
    "人物必须保留原来的年龄感、性别气质、脸型、头部朝向、五官位置、视线、眼型眼色、发型、肤色、服装主色和真实佩饰；不得正脸化、镜像、美化成通用网红脸或娃娃脸。"
    "宠物必须保留品种、体态、姿势、耳朵、连续毛色花纹、眼色、口鼻、尾巴和项圈，不得拟人化或加衣服。物体必须保留轮廓、朝向、材质、主色和识别部件，不得添加五官。"
    "保持原构图和已看见的身体范围：近景仍是近景，只在外侧增加留白；不得补画原图看不到的身体或新姿势。"
    "删除原背景、杯子、吸管、食物、手机、标牌、文字、Logo 和前景手，除非它们就是主体；被遮挡服装恢复为简单连续色块，不得保留或发明字母。"
    "只出现一个主体，完整头发和轮廓不得触边，四周保留明显留白，不要把人物放大到填满画面。背景通常使用均匀暖白纯色；只有主体存在大面积白毛、白衣或其他白色区域时，才改用亮度低一档的浅暖灰纯色，以便与主体白色分离。背景必须从中心到四角完全同色，不要渐变、纸张纹理、光影、纯白背景、卡片、边框、角标或地面色块。"
    "使用清晰轮廓、连续大色块和十四到十八个有意颜色；新增层次只放在连续的头发、衣服或毛色区域。脸部以一个肤色为主，最多一块低饱和、低对比、连续的轻阴影；不要橙红重阴影、白色鼻梁高光或脸部高光条。深色头发保留一到两块接近主发色的低饱和高光，不要整片近黑或银灰粗条纹。"
    "清楚可见的眼睛必须保持原眼型、睁开程度、眼色和视线；人物眼白、虹膜和较小瞳孔分层，宠物不得强加人类眼白。两侧脸颊保持主肤色，不添加圆形或椭圆腮红。嘴巴保留原表情方向，但即使原图张嘴也合并为一条闭合的低饱和暗粉细线，不画口腔、牙齿、白色间隙、唇形、红唇、厚唇或填充黑嘴。"
    "只输出插画，不要像素格、方块、实体拼豆、三维光照、网格、编号、文字、水印、渐变、纹理、脸部散点、腮红色块或夸张大眼。"
)


SEEDREAM_REFERENCE_PIXEL_EDIT_PROMPT_ZH = (
    "只把参考图中同一个主体改成精致的二维方形像素角色，供后续转换为专业拼豆图纸。只允许修改画风、背景和清理无关遮挡，其余特征保持不变。"
    "人物必须保留原来的年龄感、性别气质、脸型、头部朝向、五官位置、视线、眼型眼色、发型、肤色、服装主色和真实佩饰；不得正脸化、镜像、美化成通用网红脸或娃娃脸。"
    "宠物必须保留品种、体态、姿势、耳朵、连续毛色花纹、眼色、口鼻、尾巴和项圈，不得拟人化或加衣服。物体必须保留轮廓、朝向、材质、主色和识别部件，不得添加五官。"
    "保持原构图和已看见的身体范围：近景仍是近景，只在外侧增加留白；不得补画原图看不到的身体或新姿势。删除原背景、杯子、吸管、食物、手机、标牌、文字、Logo 和前景手，除非它们就是主体；被遮挡服装恢复为简单连续区域，不得保留或发明字母。"
    "只出现一个主体，完整头发和轮廓不得触边，四周保留明显留白，不要放大到填满画面。背景通常使用均匀暖白纯色；只有主体存在大面积白毛、白衣或其他白色区域时，才使用亮度低一档的浅暖灰纯色。背景从中心到四角必须完全同色，不要渐变、纹理、光影、卡片、边框、角标或地面色块。"
    "直接设计为平面的二维方形像素艺术，不是先画平滑插画再套像素滤镜。使用统一的方形像素节奏、清晰阶梯轮廓、硬边和单格纯色；不要抗锯齿雾边。不要画可见网格线、编号、拼豆孔、实体拼豆、积木、体素、方砖接缝、凸起、倒角、厚度、投影或三维体积光。"
    "全图使用十八到二十四个有意颜色。脸部以一个肤色为主，最多一块低饱和、低对比、连续的轻阴影；不要腮红圆块、鼻梁高光、脸部散点或零碎肤色。头发使用两到四块连续层次，深色头发必须有接近主发色的低饱和高光，不能整片近黑。衣服或毛色使用两到四块连续层次。只允许在眼睛、嘴、真实佩饰和头发高光中出现少量一到两格的有意细节，禁止随机噪点、抖色和棋盘格。"
    "清楚可见的眼睛必须保持原眼型、眼角方向、睁开程度、眼距、眼色和视线，眼睛在脸上的宽高比例不得放大。人物眼睛使用受控深色上轮廓、可见眼白、独立虹膜和更小瞳孔；瞳孔不得吞掉虹膜或眼白。宠物不得强加人类眼白。禁止通用圆形动漫大眼、填充黑眼、黑条、点眼或闭眼。"
    "嘴巴保持原表情方向，简化为短而细的低饱和暗粉线或小微笑；不画口腔、牙齿、白色间隙、红唇、厚唇、填充黑嘴、方形嘴或竖直嘴块。鼻子不画或只保留极小低对比提示。"
    "只输出干净像素角色，不要文字、水印、Logo、背景场景、照片质感、平滑渐变、空气感、写实皮肤、布料纹理、碎发噪点或戏剧光照。"
)


SEEDREAM_REFERENCE_PIXEL_EDIT_PROMPT_ZH_V4 = (
    "把参考图中的唯一主体编辑成专业拼豆图纸用的二维方形像素角色，只修改画风、纯色背景和无关遮挡，不重构主体身份。"
    "人物必须保留年龄感、性别气质、脸型、头部朝向、五官位置、眼型眼色、睁开程度、视线、发型、肤色、服装主色和已有真实佩饰；不得正脸化、镜像、改成通用娃娃脸，也不得给原图没有眼镜的人添加眼镜。"
    "宠物保留品种、姿势、耳朵、连续毛色花纹、眼色、口鼻、尾巴和项圈，不得拟人化；物体保留轮廓、朝向、主色和识别部件，不得添加五官。"
    "保持原图已看见的身体范围。完整头发不得触边；原图已见的颈、肩和上半身必须保留，不得裁成大头头像。近景只在主体外侧补纯色背景留白，不得补画看不见的身体或新姿势。"
    "删除原背景、杯子、吸管、食物、手机、标牌、文字、Logo 和遮挡主体的前景手，除非它们就是主体。只出现一个主体，四周有明显留白；背景从中心到四角完全同色，不要卡片、边框、角标、地面、渐变、纹理或光影。"
    "直接按统一逻辑像素设计，不是平滑插画套滤镜。使用整齐方形像素节奏、硬边、清晰阶梯轮廓和单格纯色；每个逻辑像素内部也必须完全同色，不要抗锯齿、雾边、反光或柔光。"
    "不要可见网格、编号、拼豆孔、实体拼豆、积木、体素、砖缝、凸起、倒角、厚度、投影或三维体积光。全图使用十八到二十四个有意颜色，禁止随机散点、抖色和棋盘格。"
    "脸部使用一个主肤色，不得把左右脸分成明暗两半，不得在脸颊、鼻周或眼下铺橙红、珊瑚红、腮红或高光大色块。若需要立体感，只在外侧下颌保留一条最多一到两像素宽、接近主肤色的连续轻阴影。"
    "纯黑只用于小瞳孔、细轮廓和极小缝隙。黑发主体必须使用可区分的深蓝灰或炭灰，并有两到四块连续层次；不得把头发或衣服填成一整片纯黑。"
    "眼睛严格保持原眼型、眼角方向、眼距、宽高比例、眼色和视线；人物眼睛保留可见眼白、独立虹膜和更小瞳孔，瞳孔不得吞掉虹膜或眼白。禁止通用圆形大眼、填黑眼、黑条、点眼或闭眼。"
    "嘴巴保持原表情方向，只用短而细的低饱和暗粉线；不要口腔、牙齿、白缝、红唇、厚唇、填黑嘴或方形嘴。只输出干净像素角色，不要文字、水印、照片质感、写实皮肤、布料纹理或戏剧光照。"
)


def _append_size_guidance(parts: list[str], size_mode: str | None, *, language: str) -> None:
    if (size_mode or "").strip().lower() != "small":
        return
    parts.append(
        SMALL_PATTERN_GUIDANCE_ZH if language == "zh" else SMALL_PATTERN_GUIDANCE_EN
    )


def build_final_prompt(
    prompt_template: str | None,
    user_prompt: str | None,
    size_mode: str | None = None,
) -> str:
    """Build the positive prompt from shared rules, style template, and optional user text."""
    template = (prompt_template or "").strip()
    user = (user_prompt or "").strip()

    if not template:
        raise NonRetryableError("promptTemplate is empty")

    parts = [BASE_POSITIVE_PROMPT]
    _append_size_guidance(parts, size_mode, language="en")
    parts.append(f"Style: {template}")
    if user:
        parts.append(f"User note: {user}")
    return "\n".join(parts)


def build_negative_prompt(negative_prompt_template: str | None) -> str:
    template = (negative_prompt_template or "").strip()
    if not template:
        return BASE_NEGATIVE_PROMPT
    return f"{BASE_NEGATIVE_PROMPT}, {template}"


def append_negative_prompt(prompt: str, negative_prompt: str | None) -> str:
    negative = (negative_prompt or "").strip()
    if not negative:
        return prompt
    return f"{prompt}\n\nAvoid: {negative}"


def build_refined_product_source_prompt(
    prompt_template: str | None,
    user_prompt: str | None,
) -> str:
    """Frozen REFINED_PRODUCT_SOURCE_V1 adapter for the internal beta only."""
    template = (prompt_template or "").strip()
    user = (user_prompt or "").strip()
    if not template:
        raise NonRetryableError("promptTemplate is empty")
    contract = (
        "Use the uploaded image as the sole identity reference. Create a clean commercial design source for a larger bead-pattern product, not a photo filter and not a physical bead board. "
        "Keep the subject centered, complete, and inside comfortable blank margins. Preserve the strongest identity anchors: silhouette, face or muzzle relationship, hairstyle or ears, main colour relationships, recognisable markings, accessories, expression and pose. "
        "Remove photographic background and meaningless microtexture. Use clear continuous outlines and connected main colour regions. Keep useful secondary markings and expression structure, but avoid hair-strand noise, tiny highlights, dithering, dense gradients and random speckles. "
        "Use a plain white or minimal non-narrative background. Do not add text, logos, watermarks, grids, bead holes, mockups, UI, borders, invented accessories or a different subject. "
        "Do not force a small grid, do not make an extreme flat icon, and do not imitate any named competitor."
    )
    parts = [contract, f"Style target: {template}"]
    if user:
        parts.append(f"User detail: {user}")
    return "\n".join(parts)


def build_seedream_reference_edit_prompt(
    prompt_template: str | None,
    user_prompt: str | None,
    size_mode: str | None = None,
) -> str:
    """Build a concise Seedream image-edit prompt for a compact style template."""
    template = (prompt_template or "").strip()
    user = (user_prompt or "").strip()
    if not template:
        raise NonRetryableError("promptTemplate is empty")

    parts = [SEEDREAM_REFERENCE_EDIT_PROMPT]
    _append_size_guidance(parts, size_mode, language="en")
    parts.append(f"Style target: {template}")
    if user:
        parts.append(f"Optional user detail: {user}")
    return "\n".join(parts)


def build_seedream_reference_edit_prompt_zh(
    prompt_template: str | None,
    user_prompt: str | None,
    size_mode: str | None = None,
) -> str:
    """Build a concise Chinese Seedream edit instruction for Doubao models."""
    template = (prompt_template or "").strip()
    user = (user_prompt or "").strip()
    if not template:
        raise NonRetryableError("promptTemplate is empty")

    parts = [SEEDREAM_REFERENCE_EDIT_PROMPT_ZH]
    _append_size_guidance(parts, size_mode, language="zh")
    parts.append(f"目标风格：{template}")
    if user:
        parts.append(f"用户补充：{user}")
    return "\n".join(parts)


def build_seedream_small_character_prompt_zh(
    prompt_template: str | None,
    user_prompt: str | None,
    size_mode: str | None = None,
) -> str:
    """Build the dedicated small-character Seedream edit prompt."""
    template = (prompt_template or "").strip()
    user = (user_prompt or "").strip()
    if not template:
        raise NonRetryableError("promptTemplate is empty")

    parts = [SEEDREAM_SMALL_CHARACTER_PROMPT_ZH, f"目标风格：{template}"]
    if user:
        parts.append(f"用户补充：{user}")
    return "\n".join(parts)


def build_seedream_small_character_prompt_zh_v2(
    prompt_template: str | None,
    user_prompt: str | None,
    size_mode: str | None = None,
) -> str:
    """Build the low-logical-grid small-character Seedream edit prompt."""
    template = (prompt_template or "").strip()
    user = (user_prompt or "").strip()
    if not template:
        raise NonRetryableError("promptTemplate is empty")

    parts = [SEEDREAM_SMALL_CHARACTER_PROMPT_ZH_V2, f"目标风格：{template}"]
    if user:
        parts.append(f"用户补充：{user}")
    return "\n".join(parts)


def build_seedream_small_pet_prompt_zh(
    prompt_template: str | None,
    user_prompt: str | None,
    size_mode: str | None = None,
) -> str:
    """Build the dedicated small-pet Seedream edit prompt."""
    template = (prompt_template or "").strip()
    user = (user_prompt or "").strip()
    if not template:
        raise NonRetryableError("promptTemplate is empty")

    parts = [SEEDREAM_SMALL_PET_PROMPT_ZH, f"目标风格：{template}"]
    if user:
        parts.append(f"用户补充：{user}")
    return "\n".join(parts)


def build_seedream_reference_pixel_edit_prompt_zh(
    prompt_template: str | None,
    user_prompt: str | None,
    size_mode: str | None = None,
) -> str:
    """Build a concise Chinese flat-pixel edit instruction for Seedream."""
    template = (prompt_template or "").strip()
    user = (user_prompt or "").strip()
    if not template:
        raise NonRetryableError("promptTemplate is empty")

    parts = [SEEDREAM_REFERENCE_PIXEL_EDIT_PROMPT_ZH]
    _append_size_guidance(parts, size_mode, language="zh")
    parts.append(f"目标风格：{template}")
    if user:
        parts.append(f"用户补充：{user}")
    return "\n".join(parts)


def build_seedream_reference_pixel_edit_prompt_zh_v4(
    prompt_template: str | None,
    user_prompt: str | None,
    size_mode: str | None = None,
) -> str:
    """Build the stricter concise flat-pixel edit instruction for Seedream."""
    template = (prompt_template or "").strip()
    user = (user_prompt or "").strip()
    if not template:
        raise NonRetryableError("promptTemplate is empty")

    parts = [SEEDREAM_REFERENCE_PIXEL_EDIT_PROMPT_ZH_V4]
    _append_size_guidance(parts, size_mode, language="zh")
    parts.append(f"目标风格：{template}")
    if user:
        parts.append(f"用户补充：{user}")
    return "\n".join(parts)
