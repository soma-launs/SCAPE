"""Host-owned investigation topology for SCP-093's Blue Test."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping


def _node(
    node_id: str,
    title: str,
    state: str,
    goal: str,
    location: str,
    viewpoint: str,
    event_ids: list[str],
    *,
    visible: list[str] | None = None,
    camera_only: list[str] | None = None,
    control_only: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "id": node_id,
        "title": title,
        "state_summary": state,
        "player_goal": goal,
        "location": location,
        "viewpoint": viewpoint,
        "visible_observations": visible or [],
        "camera_only_observations": camera_only or [],
        "control_only_observations": control_only or [],
        "source_event_ids": event_ids,
    }


def _edge(
    edge_id: str,
    source: str,
    target: str,
    event_id: str,
    observations: list[str],
    *,
    trigger: str = "visual_observation",
    requires: list[str] | None = None,
    sets: list[str] | None = None,
    confidence: float = 0.75,
) -> dict[str, Any]:
    return {
        "id": edge_id,
        "source": source,
        "target": target,
        "trigger_type": trigger,
        "event_id": event_id,
        "required_observations": observations,
        "required_state_flags": requires or [],
        "set_state_flags": sets or [],
        "min_confidence": confidence,
    }


def build_scp093_blue_investigation_plan() -> dict[str, Any]:
    """Return the deterministic node slots, hub cycles, guards, and epilogue."""

    nodes = [
        _node("test_start", "Blue Test Begins", "Control activates Mirror Test 1 while SCP-093 emits blue light.", "Observe the test start", "SCP laboratory", "control", ["E001"], control_only=["blue_test_active"]),
        _node("subject_enters_mirror", "Subject Enters Mirror", "D-20384 approaches and passes through the mirror holding blue SCP-093.", "Cross the mirror", "SCP laboratory mirror", "control", ["E002"], control_only=["subject_crosses_mirror"]),
        _node("mirror_becomes_landscape", "Mirror Becomes a Landscape", "The reflection remains normal until the subject clears it, then becomes a blue-tinted open plain.", "Observe the mirror transition", "SCP laboratory mirror", "control", ["E003"], control_only=["mirror_landscape_visible"]),
        _node("blue_plain", "Blue Lowland Plain", "An eye-level camera surveys empty grassland under a heavy recorded blue tint; no trees or living beings are visible.", "Survey the plain", "otherworld plain", "camera", ["E004"], visible=["empty_grassland"], camera_only=["blue_tint_visible"]),
        _node("dying_grass_hole", "Dying Grass and the Hole", "After a long walk, grass dies around a primitive round hole cut into bare ground.", "Reach and inspect the hole", "otherworld plain", "player", ["E005"], visible=["dying_grass", "primitive_hole"]),
        _node("pulley_descent_start", "Pulley Descent", "The cable tightens above the dark shaft as the subject begins descending by hand.", "Begin the descent", "shaft mouth", "player", ["E006"], visible=["descent_started"]),
        _node("shaft_bottom", "Bottom of the Shaft", "The subject reaches the dirt bottom after one hundred meters of cable with no ladder in sight.", "Reach the bottom", "underground shaft", "player", ["E007"], visible=["shaft_bottom_reached"]),
        _node("field_light", "Field Light in Dirt", "A portable field light cuts across bare dirt walls and an otherwise empty floor.", "Illuminate the passage", "underground shaft", "player", ["E008"], visible=["field_light_active"]),
        _node("dirt_passage", "Dirt Passage", "The subject advances through the dirt passage while the recording remains blue although he reports ordinary colors.", "Follow the passage", "underground passage", "player", ["E009"], visible=["passage_ahead"], camera_only=["camera_blue_player_normal"]),
        _node("firearm_ready", "Firearm Prepared", "The camera catches the subject readying a firearm before advancing toward distant light.", "Prepare and continue", "underground passage", "camera", ["E010"], camera_only=["firearm_prepared"]),
        _node("corridor_hub", "Six-Door Corridor Hub", "A foul concrete corridor has three sealed doors on each side and a seventh door blocked by rusty retail shelving at the far end.", "Choose one unexamined door", "concrete corridor", "player", ["E011"], visible=["six_side_doors", "blocked_door_seven"]),
        _node("right_one_locked", "Right Door One Locked", "The first right-hand door stays shut when its locked handle is tested.", "Confirm the lock", "concrete corridor right side", "player", ["E012"], visible=["right_one_locked"]),
        _node("right_two_blocked", "Right Door Two Blocked", "The second right-hand door is unlocked but yields only slightly against something heavy behind it.", "Confirm the obstruction", "concrete corridor right side", "player", ["E012"], visible=["right_two_blocked"]),
        _node("right_three_locked", "Right Door Three Locked", "The third right-hand door is firmly locked and does not open.", "Confirm the lock", "concrete corridor right side", "player", ["E012"], visible=["right_three_locked"]),
        _node("left_three_open", "Left Door Three Opens", "The third left-hand door opens fully into a brightly lit bare room.", "Enter the open room", "concrete corridor left side", "player", ["E012"], visible=["left_three_open"]),
        _node("left_three_brown_room", "Brown-Coated Empty Room", "The empty room has filthy walls coated in brown material resembling melted plastic.", "Inspect the wall coating", "left room three", "player", ["E013"], visible=["brown_wall_coating"]),
        _node("left_two_no_handle", "Left Door Two Has No Handle", "The second left door has no handle and its empty spindle hole is plugged with unknown material.", "Inspect the missing handle", "concrete corridor left side", "player", ["E014"], visible=["left_two_handle_missing"]),
        _node("left_one_broken_key", "Broken Key in Left Door One", "A broken key stem and ridges remain lodged in the lock of the first left door.", "Manipulate the broken key", "concrete corridor left side", "player", ["E014"], visible=["broken_key_in_lock"]),
        _node("left_one_opens", "Left Door One Opens", "The improvised key turn opens the door and a wave of foul air makes the subject cough.", "Enter the foul room", "left room one doorway", "player", ["E015"], visible=["left_one_open", "subject_coughing"]),
        _node("left_one_contents", "Makeshift Living Space", "A clean floor holds a blanket cot, food crates, dry bottles, and a closed unmarked book beneath a brown-coated ceiling.", "Inspect the room contents", "left room one", "player", ["E016"], visible=["cot_and_crates", "closed_book"]),
        _node("article_sample", "Intact Article Sample", "A wall of brittle clippings collapses at a touch except for one intact sheet placed in a sample container.", "Secure the intact clipping", "left room one", "player", ["E017"], visible=["article_sample_secured"]),
        _node("screech_interruption", "Screeching Interruption", "Before the book is touched, the video judders during a brief metallic screech and the subject freezes beside it.", "Wait for communication to return", "left room one", "player", ["E018"], visible=["book_untouched", "video_judder"]),
        _node("control_no_request", "Control Made No Request", "In the laboratory, control personnel have removed their headsets and signal that no instruction was sent during the interruption.", "Verify the communication mismatch", "SCP control room", "control", ["E019"], control_only=["no_request_sent"]),
        _node("left_one_door_closing", "Door Closing by Itself", "Back in the room feed, the open door slowly swings shut without anyone touching it.", "Leave before it closes", "left room one", "player", ["E020"], visible=["door_closing_unaided"]),
        _node("door_seven_figure", "Figure at Door Seven", "During the camera pan, a vague face appears through a narrow crack in the seventh door before it silently closes.", "Register the brief figure", "concrete corridor", "camera", ["E021"], camera_only=["figure_in_door_seven"]),
        _node("right_two_forced", "Force Right Door Two", "Repeated impacts push the blocked second right door open just enough for an angled view.", "Make a viewing gap", "concrete corridor right side", "player", ["E022"], visible=["right_two_gap_open"]),
        _node("right_two_interior", "Hand Beyond the Door", "Through the gap are a cork board, a food box, and a motionless human hand lying palm-up.", "Inspect without entering", "right room two", "player", ["E022"], visible=["palm_up_hand", "cork_board"]),
        _node("retreat_from_corridor", "Retreat from the Corridor", "Every accessible door has been checked; the subject closes the gap and turns toward the dirt tunnel as the stench worsens.", "Begin the return", "concrete corridor", "player", ["E023"], visible=["corridor_investigation_complete"]),
        _node("cable_surge", "Cable Surge", "Control watches an extra hundred meters of cable race through the pulley, fall slack, and tighten again.", "Monitor the anomalous cable", "SCP control room", "control", ["E024"], control_only=["extra_cable_surge"]),
        _node("rope_pulls_subject", "Rope Pulls the Subject Up", "In the shaft the taut line drags the subject upward while his hands are not climbing.", "Survive the forced ascent", "underground shaft", "player", ["E025"], visible=["rope_pulling_upward"]),
        _node("plain_return_900", "Nine Hundred Steps Back", "The subject emerges into the unchanged plain and follows the cable for nine hundred steps.", "Return along the cable", "otherworld plain", "player", ["E026"], visible=["return_path_followed"]),
        _node("angled_cable", "Cable Turns at a Right Angle", "The cable reaches a point in the grass then continues sideways at a sharp ninety-degree angle.", "Trace the impossible bend", "otherworld plain", "player", ["E027"], visible=["cable_right_angle"]),
        _node("thirty_seven_figures", "Thirty-Seven Silent Figures", "A full camera turn reveals thirty-seven indistinct figures standing silently behind the subject, untouched by the blue tint.", "Recognize the crowd", "otherworld plain", "camera", ["E028"], camera_only=["thirty_seven_figures"]),
        _node("cable_reeling", "Cable Reeled Against Resistance", "The taut angled cable cuts through moving grass as control rapidly reels in the slack.", "Follow the cable motion", "otherworld plain", "player", ["E029"], visible=["cable_reeling"]),
        _node("cable_twang", "Cable Twang", "The moving line strikes resistance, vibrates with a sharp recoil, then abruptly releases its slack.", "Observe the resistance", "otherworld plain", "player", ["E030"], visible=["cable_twang"]),
        _node("five_shots", "Five Shots at an Unseen Target", "The subject turns toward something outside the camera view, screams, and fires five times while retreating.", "Run toward the origin", "otherworld plain", "camera", ["E031"], camera_only=["five_shots_fired"]),
        _node("floating_cable_point", "Cable Vanishes in Midair", "The camera approaches a point where the cable disappears into empty air, then drops toward the floor as the subject crosses it.", "Cross the invisible threshold", "otherworld origin", "player", ["E032"], visible=["cable_vanishes_midair"]),
        _node("mirror_reflection_returns", "Mirror Reflection Returns", "The laboratory mirror takes five seconds to become reflective again while recovered SCP-093 remains blue.", "Confirm recovery", "SCP laboratory", "control", ["E033"], control_only=["mirror_reflection_restored"]),
        _node("recovered_fluid", "Vile Fluid on the Clothing", "A foul liquid stains the recovered subject's sleeves around both hands and dries rapidly.", "Document the residue", "SCP recovery area", "control", ["E034"], control_only=["fluid_on_sleeves"]),
        _node("giant_at_mirror", "Giant Crawling Toward the Mirror", "Before reflection returns, control sees a featureless humanoid fifty times human size dragging itself toward the mirror, with shot marks on its smooth face.", "Record the final mirror view", "SCP laboratory mirror", "control", ["E035"], control_only=["giant_approaches_mirror"]),
        _node("recovered_article", "Recovered Newspaper Article", "The field kit contains the intact newspaper clipping, sealed and filed with its contents obscured.", "Log the recovered article", "SCP evidence room", "control", ["E036"], control_only=["article_recovered"]),
        _node("green_test_terminal", "Next Test Classified Green", "The Blue Test record closes and the next mirror trial is marked as the Green Test.", "End the Blue Test", "SCP records", "control", ["E037"], control_only=["blue_test_ended"]),
    ]

    edges: list[dict[str, Any]] = []
    linear = [
        "test_start", "subject_enters_mirror", "mirror_becomes_landscape",
        "blue_plain", "dying_grass_hole", "pulley_descent_start", "shaft_bottom",
        "field_light", "dirt_passage", "firearm_ready", "corridor_hub",
    ]
    for index, (source, target) in enumerate(zip(linear, linear[1:]), 1):
        edges.append(_edge(f"pre_{index:02d}", source, target, f"pre_{index:02d}", [nodes[index]["visible_observations"][0] if nodes[index]["visible_observations"] else (nodes[index]["camera_only_observations"] or nodes[index]["control_only_observations"])[0]], trigger="objective_complete"))

    branch_specs = [
        ("inspect_right_one", "right_one_locked", "checked_right_one"),
        ("inspect_right_two_blocked", "right_two_blocked", "checked_right_two_blocked"),
        ("inspect_right_three", "right_three_locked", "checked_right_three"),
        ("inspect_left_two", "left_two_no_handle", "checked_left_two"),
    ]
    for edge_id, target, flag in branch_specs:
        edges.append(_edge(edge_id, "corridor_hub", target, edge_id, ["selected_" + target], trigger="player_action"))
        edges.append(_edge("return_" + target, target, "corridor_hub", "return_" + target, [nodes[next(i for i, n in enumerate(nodes) if n["id"] == target)]["visible_observations"][0]], trigger="objective_complete", sets=[flag]))

    edges.extend(
        [
            _edge("inspect_left_three", "corridor_hub", "left_three_open", "inspect_left_three", ["selected_left_three"], trigger="player_action"),
            _edge("enter_left_three", "left_three_open", "left_three_brown_room", "enter_left_three", ["left_three_open"], trigger="objective_complete"),
            _edge("return_left_three", "left_three_brown_room", "corridor_hub", "return_left_three", ["brown_wall_coating"], trigger="objective_complete", sets=["checked_left_three"]),
            _edge("inspect_left_one", "corridor_hub", "left_one_broken_key", "inspect_left_one", ["selected_left_one"], trigger="player_action"),
            _edge("open_left_one", "left_one_broken_key", "left_one_opens", "open_left_one", ["broken_key_in_lock"], trigger="player_action"),
            _edge("enter_left_one", "left_one_opens", "left_one_contents", "enter_left_one", ["left_one_open"], trigger="objective_complete"),
            _edge("inspect_left_one_contents", "left_one_contents", "article_sample", "inspect_left_one_contents", ["cot_and_crates", "closed_book"], trigger="visual_observation"),
            _edge("secure_article", "article_sample", "screech_interruption", "secure_article", ["article_sample_secured"], trigger="objective_complete", sets=["article_retrieved"]),
            _edge("screech_to_control", "screech_interruption", "control_no_request", "screech_to_control", ["video_judder"], trigger="automatic"),
            _edge("control_to_closing_door", "control_no_request", "left_one_door_closing", "control_to_closing_door", ["no_request_sent"], trigger="control_instruction"),
            _edge("leave_closing_room", "left_one_door_closing", "door_seven_figure", "leave_closing_room", ["door_closing_unaided"], trigger="player_action"),
            _edge("figure_to_hub", "door_seven_figure", "corridor_hub", "figure_to_hub", ["figure_in_door_seven"], trigger="visual_observation", sets=["checked_left_one", "figure_observed"]),
            _edge("force_right_two", "corridor_hub", "right_two_forced", "force_right_two", ["selected_right_two_again"], trigger="player_action", requires=["checked_right_two_blocked", "checked_left_one"]),
            _edge("peek_right_two", "right_two_forced", "right_two_interior", "peek_right_two", ["right_two_gap_open"], trigger="objective_complete"),
            _edge("return_right_two", "right_two_interior", "corridor_hub", "return_right_two", ["palm_up_hand"], trigger="objective_complete", sets=["checked_right_two_forced"]),
        ]
    )
    required_checks = [
        "checked_right_one", "checked_right_two_blocked", "checked_right_three",
        "checked_left_three", "checked_left_two", "checked_left_one",
        "checked_right_two_forced", "article_retrieved",
    ]
    edges.append(_edge("leave_corridor", "corridor_hub", "retreat_from_corridor", "leave_corridor", ["all_required_doors_checked"], trigger="objective_complete", requires=required_checks, sets=["retreat_started"]))

    return_nodes = [
        "retreat_from_corridor", "cable_surge", "rope_pulls_subject",
        "plain_return_900", "angled_cable", "thirty_seven_figures",
        "cable_reeling", "cable_twang", "five_shots", "floating_cable_point",
        "mirror_reflection_returns", "recovered_fluid", "giant_at_mirror",
        "recovered_article", "green_test_terminal",
    ]
    by_id = {node["id"]: node for node in nodes}
    for index, (source, target) in enumerate(zip(return_nodes, return_nodes[1:]), 1):
        target_node = by_id[target]
        observations = (
            target_node["visible_observations"]
            or target_node["camera_only_observations"]
            or target_node["control_only_observations"]
        )
        edges.append(_edge(f"return_{index:02d}", source, target, f"return_{index:02d}", [observations[0]], trigger="ending" if target == "green_test_terminal" else "objective_complete"))

    return {
        "story_id": "scp_093_blue_test_host_authored_v3",
        "initial_node_id": "test_start",
        "initial_state_flags": [],
        "nodes": nodes,
        "edges": edges,
    }


SCP093_SCENE_PROMPT_OVERRIDES: dict[str, tuple[str, str]] = {
    "corridor_hub": (
        "A stained concrete corridor stretches ahead at eye level, with three sealed doors on each side and a seventh door blocked by collapsed rusted retail shelving at the far end. Damp ceiling lights cast uneven pools of pale light across the narrow floor.",
        "얼룩진 콘크리트 복도가 눈높이 앞으로 뻗어 있고 양쪽에는 봉인된 문이 세 개씩 있으며, 맨 끝의 일곱 번째 문은 무너진 녹슨 진열대에 막혀 있다. 축축한 천장 조명이 좁은 바닥에 희미하고 불규칙한 빛을 드리운다.",
    ),
    "left_three_brown_room": (
        "The player stands inside a bare concrete room whose walls are coated with thick brown material resembling melted plastic. The uneven coating glistens beneath bright ceiling fixtures while the floor remains empty.",
        "플레이어는 녹은 플라스틱처럼 보이는 두꺼운 갈색 물질이 벽을 뒤덮은 텅 빈 콘크리트 방 안에 서 있다. 울퉁불퉁한 피막은 밝은 천장 조명 아래 번들거리고 바닥에는 아무것도 없다.",
    ),
    "control_no_request": (
        "A fixed control-room camera shows two personnel with their headsets set aside, exchanging confused hand gestures beside an indistinct live feed of the subject standing near the untouched book. Only blank equipment surfaces surround them.",
        "고정된 통제실 카메라에는 헤드셋을 내려놓은 요원 두 명이 손대지 않은 책 옆에 선 피험자의 흐릿한 실시간 영상을 보며 당황한 손짓을 주고받는 모습이 보인다. 주변 장비의 표면은 모두 비어 있다.",
    ),
    "screech_interruption": (
        "The first-person video feed tears into horizontal distortions as the subject freezes beside the still-closed book. The camera shudders for several seconds while his empty hands remain suspended above the floor.",
        "피험자가 여전히 닫힌 책 옆에서 멈춰 서자 1인칭 영상이 수평 왜곡으로 찢어진다. 빈손을 바닥 위에 멈춘 채 카메라가 몇 초 동안 흔들린다.",
    ),
    "retreat_from_corridor": (
        "The player closes the narrow gap in the second right door and turns toward the dirt tunnel entrance. Under the flickering corridor lights, the checked doors recede behind as the player walks away across the gritty floor.",
        "플레이어는 오른쪽 두 번째 문의 좁은 틈을 닫고 흙 터널 입구 쪽으로 몸을 돌린다. 깜빡이는 복도 조명 아래, 확인을 마친 문들이 뒤로 멀어지는 가운데 거친 바닥을 걸어간다.",
    ),
    "cable_surge": (
        "A fixed laboratory camera frames a steel cable racing through the pulley, spilling into loose coils across the floor before snapping taut again. Control personnel recoil from the machinery while the live mirror feed remains in the background.",
        "고정된 실험실 카메라에 강철 케이블이 도르래를 빠르게 통과해 바닥에 느슨한 고리를 만들었다가 다시 팽팽해지는 모습이 잡힌다. 뒤편의 거울 실시간 영상이 유지되는 가운데 통제 요원들이 장치에서 물러선다.",
    ),
    "rope_pulls_subject": (
        "From eye level inside the earthen shaft, a taut rope drags the subject upward while his open hands scrape uselessly against the dirt walls. His boots swing clear of any foothold as loose soil falls past the camera.",
        "흙으로 된 수직 통로 안의 눈높이 시점에서 팽팽한 밧줄이 피험자를 위로 끌어올리고, 펼친 손은 흙벽을 헛되이 긁는다. 발 디딜 곳 없이 장화가 흔들리고 느슨한 흙이 카메라 옆으로 떨어진다.",
    ),
    "plain_return_900": (
        "The subject walks across the same blue-tinted grassy plain, following the cable as it stretches far toward the horizon. The primitive hole shrinks behind him while the long unbroken line continues ahead through the grass.",
        "피험자는 수평선 멀리 이어지는 케이블을 따라 푸른빛이 도는 같은 초원을 걷는다. 뒤쪽의 원시적인 구멍은 점점 작아지고 끊기지 않은 긴 선은 풀 사이로 계속 이어진다.",
    ),
    "angled_cable": (
        "At eye level, the cable reaches a single point in the grass and then turns sharply ninety degrees across the ground. Flattened blades trace the impossible sideways route into the blue-tinted distance.",
        "눈높이에서 케이블은 풀밭의 한 지점에 닿은 뒤 지면을 따라 정확히 90도로 급격히 꺾인다. 눌린 풀잎이 푸른빛의 먼 곳까지 이어지는 불가능한 옆 방향 경로를 드러낸다.",
    ),
    "thirty_seven_figures": (
        "A slow full-circle camera pan reveals thirty-seven indistinct motionless figures standing behind the subject across the grass. Their features cannot be resolved, and unlike the landscape their silhouettes carry no recorded blue tint.",
        "카메라가 천천히 한 바퀴 돌자 풀밭의 피험자 뒤로 움직이지 않는 희미한 형체 37개가 서 있는 모습이 드러난다. 세부 특징은 식별되지 않으며 풍경과 달리 그 실루엣에는 영상의 푸른 기운이 없다.",
    ),
    "cable_twang": (
        "The moving cable suddenly meets resistance and whips into a violent vibration, flattening grass around the taut line. It recoils toward the subject, drops loose for a moment, then tightens again.",
        "움직이던 케이블이 갑자기 저항에 걸려 격렬하게 떨리고, 팽팽한 선 주변의 풀이 납작하게 눌린다. 선은 피험자 쪽으로 튕겼다가 잠시 느슨해진 뒤 다시 팽팽해진다.",
    ),
    "five_shots": (
        "The camera catches the subject spinning toward something outside the frame and firing five rapid shots while stumbling backward. Repeated muzzle flashes light his face and spent casings scatter across the ground, but no target becomes visible.",
        "카메라에는 피험자가 화면 밖의 무언가를 향해 몸을 돌려 뒷걸음치며 빠르게 다섯 발을 쏘는 모습이 잡힌다. 연속된 총구 섬광이 얼굴을 밝히고 탄피가 바닥에 흩어지지만 표적은 끝내 보이지 않는다.",
    ),
    "floating_cable_point": (
        "The first-person camera follows the cable to a precise point where it disappears into empty air. As the subject passes through that point, the remaining line races away and the camera tips down toward the bare floor beyond the threshold.",
        "1인칭 카메라는 케이블이 허공 속 정확한 한 지점에서 사라지는 곳까지 선을 따라간다. 피험자가 그 지점을 통과하자 남은 선이 빠르게 사라지고 카메라는 경계 너머의 맨바닥을 향해 기울어진다.",
    ),
    "mirror_reflection_returns": (
        "A fixed laboratory camera watches the mirror's otherworld view fade over five seconds until the normal room reflection returns. Recovered SCP-093 rests nearby, still emitting a steady blue glow.",
        "고정된 실험실 카메라는 거울 속 이세계 풍경이 5초에 걸쳐 사라지고 평범한 실내 반사가 돌아오는 모습을 지켜본다. 회수된 SCP-093은 근처에 놓여 여전히 일정한 푸른빛을 낸다.",
    ),
    "recovered_fluid": (
        "A laboratory close-up shows an unidentified wet residue staining the recovered subject's sleeves around both hands. The irregular patches visibly dry and fade before a usable sample can be collected.",
        "실험실 근접 화면에는 회수된 피험자의 양손 주변 소매를 적신 정체불명의 잔여물이 보인다. 불규칙한 얼룩은 쓸 만한 시료를 채취하기 전에 눈에 띄게 마르고 옅어진다.",
    ),
    "giant_at_mirror": (
        "Before the mirror becomes reflective, a featureless humanoid roughly fifty times human size drags itself toward the glass with extremely short arms. Several dark impact marks interrupt its otherwise smooth faceless head as it fills the remaining view.",
        "거울이 반사면으로 돌아오기 전, 사람의 약 50배 크기인 무안면 인간형 존재가 극도로 짧은 팔로 몸을 끌며 유리 쪽으로 다가온다. 화면을 가득 채우는 매끈한 얼굴 없는 머리에는 여러 개의 어두운 충격 흔적이 남아 있다.",
    ),
    "recovered_article": (
        "On a sterile evidence table, a sealed transparent sleeve holds the single recovered newspaper clipping with its printed surface turned completely away from the camera. The surrounding table and sleeve are unmarked.",
        "무균 증거물 탁자 위의 밀봉된 투명 슬리브 안에 유일하게 회수된 신문 기사 한 장이 있고, 인쇄면은 카메라 반대쪽을 완전히 향한다. 주변 탁자와 슬리브에는 아무 표식도 없다.",
    ),
    "green_test_terminal": (
        "A sterile records desk holds the sealed Blue Test evidence beside a dark inactive monitor. The room lights dim, a single green status lamp illuminates above the next empty test station, and the camera holds on the quiet laboratory.",
        "무균 기록실 책상에는 밀봉된 파란색 실험 증거물이 꺼진 모니터 옆에 놓여 있다. 실내 조명이 어두워지고 다음 빈 실험대 위의 초록색 상태등 하나가 켜진 채 카메라는 고요한 실험실을 비춘다.",
    ),
}


def apply_scp093_scene_prompt_overrides(
    refinement: Mapping[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """Remove readable UI, nonvisual claims, and unsupported visual inventions."""

    result = deepcopy(dict(refinement))
    changed: list[str] = []
    for item in result["nodes"]:
        override = SCP093_SCENE_PROMPT_OVERRIDES.get(item["id"])
        if override is None:
            continue
        item["scene_prompt"], item["scene_prompt_ko"] = override
        item["adaptation_note"] = (
            "Host safety pass removed readable UI, nonvisual exposition, or "
            "unsupported visual details while preserving the source event."
        )
        changed.append(item["id"])
    return result, changed
