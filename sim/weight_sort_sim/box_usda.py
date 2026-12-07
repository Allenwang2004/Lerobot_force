"""USDA text for one transparent round box (body + wider lid) as a single rigid body.

Plain text, so it can be written and tested without Isaac Sim. The origin is the centre of the
box's bottom face; z up. The analytic cylinders are drawn; dense SDF meshes of the same size collide.
"""

from __future__ import annotations

import math
from pathlib import Path

from .layout import BoxSpec

_TEMPLATE = """#usda 1.0
(
    defaultPrim = "Box"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "Box" (
    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
)
{{
    bool physics:rigidBodyEnabled = 1
    float physics:mass = {mass}

    def Cylinder "body" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {{
        uniform token axis = "Z"
        double radius = {body_radius}
        double height = {body_height}
        float3[] extent = [({nbr}, {nbr}, {nbh}), ({body_radius}, {body_radius}, {hbh})]
        double3 xformOp:translate = (0, 0, {hbh})
        uniform token[] xformOpOrder = ["xformOp:translate"]
        rel material:binding = </Box/Looks/Clear>
    }}

    def Cylinder "lid" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {{
        uniform token axis = "Z"
        double radius = {lid_radius}
        double height = {lid_height}
        float3[] extent = [({nlr}, {nlr}, {nlh}), ({lid_radius}, {lid_radius}, {hlh})]
        double3 xformOp:translate = (0, 0, {lid_z})
        uniform token[] xformOpOrder = ["xformOp:translate"]
        rel material:binding = </Box/Looks/Clear>
    }}

{collider_body}
{collider_lid}
{collider_groove}
{beans}
    def Scope "Looks"
    {{
        def Material "Clear"
        {{
            token outputs:mdl:surface.connect = </Box/Looks/Clear/Shader.outputs:out>
            token outputs:mdl:displacement.connect = </Box/Looks/Clear/Shader.outputs:out>
            token outputs:mdl:volume.connect = </Box/Looks/Clear/Shader.outputs:out>

            def Shader "Shader"
            {{
                uniform token info:implementationSource = "sourceAsset"
                uniform asset info:mdl:sourceAsset = @OmniPBR.mdl@
                uniform token info:mdl:sourceAsset:subIdentifier = "OmniPBR"
                color3f inputs:diffuse_color_constant = (0.93, 0.93, 0.91)
                bool inputs:enable_opacity = 1
                float inputs:opacity_constant = {opacity}
                float inputs:reflection_roughness_constant = {roughness}
                token outputs:out (
                    renderType = "material"
                )
            }}
        }}

        def Material "Bean"
        {{
            token outputs:surface.connect = </Box/Looks/Bean/Shader.outputs:surface>

            def Shader "Shader"
            {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.85, 0.66, 0.30)
                float inputs:roughness = 0.6
                token outputs:surface
            }}
        }}

        def Material "Grip" (
            prepend apiSchemas = ["PhysicsMaterialAPI"]
        )
        {{
            float physics:staticFriction = {static_friction}
            float physics:dynamicFriction = {dynamic_friction}
            float physics:restitution = 0
        }}
    }}
}}
"""


COLLIDER_SEGMENTS = 64  # around the circumference: 3.4 mm between vertices on the lid
COLLIDER_RING_STEP_M = 0.002  # vertical spacing of vertex rings on the side


def cylinder_mesh(radius: float, z0: float, z1: float) -> tuple[list, list, list]:
    """Closed cylinder triangle mesh (box frame, m): points, face vertex counts, face vertex indices.

    Dense on the side as well as at the rims, so an SDF collider tested against it finds contacts
    anywhere on the side.
    """
    rings = max(2, math.ceil((z1 - z0) / COLLIDER_RING_STEP_M) + 1)
    n = COLLIDER_SEGMENTS
    pts = []
    for k in range(rings):
        z = z0 + (z1 - z0) * k / (rings - 1)
        for i in range(n):
            a = 2 * math.pi * i / n
            pts.append((round(radius * math.cos(a), 6), round(radius * math.sin(a), 6), round(z, 6)))
    bottom, top = len(pts), len(pts) + 1
    pts += [(0.0, 0.0, round(z0, 6)), (0.0, 0.0, round(z1, 6))]
    idx = []
    for k in range(rings - 1):
        for i in range(n):
            a, b = k * n + i, k * n + (i + 1) % n
            idx += [a, b, b + n, a, b + n, a + n]
    last = (rings - 1) * n
    for i in range(n):
        idx += [bottom, (i + 1) % n, i, top, last + i, last + (i + 1) % n]
    return pts, [3] * (len(idx) // 3), idx


# Stacking groove: the lid's top holds the body of the box above 2 mm deep (user, 2026-12-07), so a
# stacked box cannot slide off the one below. Modelled as a ring on the lid's rim, above the lid, so
# the stack pitch stays body + lid height (4 boxes about 12 cm, user). Radial clearance: assumed.
GROOVE_DEPTH_M = 0.002
# Torsional friction: a curved box against a jaw touches at a point or a line and could spin about
# the contact normal (the held box pitched about the axis through the two jaw contacts). The real
# jaws have flat anti-slip pads; this patch radius stands in for their contact area. Assumed value.
TORSIONAL_PATCH_RADIUS_M = 0.005
GROOVE_CLEARANCE_M = 0.0005  # radial, at the bottom of the groove
# The groove's inner wall is chamfered 45 deg, this much wider at the top, so a box set down off
# centre slides in, as on the real boxes (user, 2026-12-07). With a square edge and 0.5 mm clearance
# a box set down 1 mm off landed on the rim and fell.
# 1.5 mm since the lid is 6.5 cm across: 2 mm left a knife edge at the rim (user, 2026-12-07).
GROOVE_CHAMFER_M = 0.0015


def ring_mesh(
    inner_radius: float, outer_radius: float, z0: float, z1: float, inner_radius_top: float | None = None
) -> tuple[list, list, list]:
    """Closed ring (annular tube) triangle mesh, outward normals; same layout as ``cylinder_mesh``.

    The inner wall runs from ``inner_radius`` at ``z0`` to ``inner_radius_top`` (default the same)
    at ``z1``: a chamfer when larger. Radii and heights in m.
    """
    top_inner = inner_radius if inner_radius_top is None else inner_radius_top
    if not (inner_radius < outer_radius and top_inner < outer_radius):
        raise ValueError("inner radius must stay below the outer radius")
    rings = max(2, math.ceil((z1 - z0) / COLLIDER_RING_STEP_M) + 1)
    n = COLLIDER_SEGMENTS
    pts = []
    for wall in ("outer", "inner"):
        for k in range(rings):
            z = z0 + (z1 - z0) * k / (rings - 1)
            radius = (
                outer_radius
                if wall == "outer"
                else inner_radius + (top_inner - inner_radius) * k / (rings - 1)
            )
            for i in range(n):
                a = 2 * math.pi * i / n
                pts.append((round(radius * math.cos(a), 6), round(radius * math.sin(a), 6), round(z, 6)))
    inner = rings * n
    idx = []
    for k in range(rings - 1):
        for i in range(n):
            a, b = k * n + i, k * n + (i + 1) % n
            idx += [a, b, b + n, a, b + n, a + n]  # outer wall, facing out
            a, b = inner + a, inner + b
            idx += [a, b + n, b, a, a + n, b + n]  # inner wall, facing the axis
    top = (rings - 1) * n
    for i in range(n):
        j = (i + 1) % n
        idx += [inner + top + i, top + i, top + j, inner + top + i, top + j, inner + top + j]
        idx += [inner + i, inner + j, j, inner + i, j, i]
    return pts, [3] * (len(idx) // 3), idx


def _collider_usda(name: str, mesh: tuple[list, list, list]) -> str:
    """Invisible SDF triangle-mesh collider.

    The robot's jaws are SDF colliders. Against the analytic cylinders, sampled only at their rims,
    a jaw pressing the middle of the side found no contact and passed into the box.
    """
    pts, counts, idx = mesh
    points = ", ".join(f"({x}, {y}, {z})" for x, y, z in pts)
    return f"""    def Mesh "{name}" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI", "PhysxSDFMeshCollisionAPI", "PhysxCollisionAPI", "MaterialBindingAPI"]
    )
    {{
        uniform token purpose = "guide"
        float physxCollision:torsionalPatchRadius = {TORSIONAL_PATCH_RADIUS_M}
        float physxCollision:minTorsionalPatchRadius = {TORSIONAL_PATCH_RADIUS_M}
        uniform token physics:approximation = "sdf"
        int physxSDFMeshCollision:sdfResolution = 128
        point3f[] points = [{points}]
        int[] faceVertexCounts = {counts}
        int[] faceVertexIndices = {idx}
        uniform token subdivisionScheme = "none"
        rel material:binding:physics = </Box/Looks/Grip> (
            bindMaterialAs = "weakerThanDescendants"
        )
    }}
"""


BEAN_DIAMETER_M = 0.007  # soybean
BOX_STATIC_FRICTION = 0.5  # assumed (see box_usda)
BOX_DYNAMIC_FRICTION = 0.4


def bean_positions(box: BoxSpec, fill: float) -> list[tuple[float, float, float]]:
    """Centres (box frame, m) of beans filling the box to ``fill`` (0-1) of its inner height.

    Hexagonal layers, offset layer to layer; deterministic, so every box with the same fill looks
    the same.
    """
    d = BEAN_DIAMETER_M
    inner_r = box.body_radius - 0.0015 - d / 2
    top = fill * (box.body_height + box.lid_height - 0.002)
    out, z, layer = [], 0.0015 + d / 2, 0
    while z <= top:
        shift = (layer % 2) * d / 2
        for row in range(-6, 7):
            y = row * d * 0.866
            for col in range(-6, 7):
                x = col * d + (row % 2) * d / 2 + shift
                if x * x + y * y <= inner_r * inner_r:
                    out.append((round(x, 5), round(y, 5), round(z, 5)))
        z += d * 0.82
        layer += 1
    return out


def _beans_usda(box: BoxSpec, fill: float) -> str:
    """Visual-only spheres (no collision, no mass: the box mass already includes the beans)."""
    if fill <= 0:
        return ""
    spheres = "\n".join(
        f"""        def Sphere "b{i}"
        {{
            double radius = {BEAN_DIAMETER_M / 2}
            double3 xformOp:translate = ({x}, {y}, {z})
            uniform token[] xformOpOrder = ["xformOp:translate"]
        }}"""
        for i, (x, y, z) in enumerate(bean_positions(box, fill))
    )
    return f"""    def Xform "beans" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {{
        rel material:binding = </Box/Looks/Bean>
{spheres}
    }}
"""


def box_usda(
    box: BoxSpec,
    mass_kg: float,
    static_friction: float = BOX_STATIC_FRICTION,
    dynamic_friction: float = BOX_DYNAMIC_FRICTION,
    roughness: float = 0.35,
    opacity: float = 0.25,
    bean_fill: float = 0.0,
) -> str:
    """USDA text of one box. Frosted, semi-transparent white like the real polypropylene boxes:
    OmniPBR with partial opacity (needs ``rtx.raytracing.fractionalCutoutOpacity``, set in
    ``isaac_env.RENDERER``). A thin-walled transmissive OmniSurface, as the workshop's vial uses,
    rendered the boxes dark grey and hid the beans; a UsdPreviewSurface rendered them opaque.
    ``bean_fill`` (0-1): how high the box is filled with (visual) beans.

    Friction: assumed values for smooth plastic, not measured. With 1.0 / 0.8 the box gripping the lid
    below could not slide while the closing jaw pushed it toward the fixed jaw, and tipped instead.
    """
    return _TEMPLATE.format(
        mass=mass_kg,
        body_radius=box.body_radius,
        body_height=box.body_height,
        nbr=-box.body_radius,
        nbh=-box.body_height / 2,
        hbh=box.body_height / 2,
        lid_radius=box.lid_radius,
        lid_height=box.lid_height,
        nlr=-box.lid_radius,
        nlh=-box.lid_height / 2,
        hlh=box.lid_height / 2,
        lid_z=box.body_height + box.lid_height / 2,
        static_friction=static_friction,
        dynamic_friction=dynamic_friction,
        roughness=roughness,
        opacity=opacity,
        collider_body=_collider_usda("body_collider", cylinder_mesh(box.body_radius, 0.0, box.body_height)),
        collider_lid=_collider_usda(
            "lid_collider", cylinder_mesh(box.lid_radius, box.body_height, box.body_height + box.lid_height)
        ),
        collider_groove=_collider_usda(
            "groove_collider",
            ring_mesh(
                box.body_radius + GROOVE_CLEARANCE_M,
                box.lid_radius,
                box.body_height + box.lid_height,
                box.body_height + box.lid_height + GROOVE_DEPTH_M,
                inner_radius_top=box.body_radius + GROOVE_CLEARANCE_M + GROOVE_CHAMFER_M,
            ),
        ),
        beans=_beans_usda(box, bean_fill),
    )


def write_box_usda(path: Path, box: BoxSpec, mass_kg: float, **kwargs: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(box_usda(box, mass_kg, **kwargs))
    return path
