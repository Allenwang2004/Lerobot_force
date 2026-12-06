"""USDA text for one transparent round box (body + wider lid) as a single rigid body.

Plain text, so it can be written and tested without Isaac Sim. The origin is the centre of the
box's bottom face; z up. Collision uses the analytic cylinders, not meshes.
"""

from __future__ import annotations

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
        prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"]
    )
    {{
        uniform token axis = "Z"
        double radius = {body_radius}
        double height = {body_height}
        float3[] extent = [({nbr}, {nbr}, {nbh}), ({body_radius}, {body_radius}, {hbh})]
        double3 xformOp:translate = (0, 0, {hbh})
        uniform token[] xformOpOrder = ["xformOp:translate"]
        rel material:binding = </Box/Looks/Clear>
        rel material:binding:physics = </Box/Looks/Grip> (
            bindMaterialAs = "weakerThanDescendants"
        )
    }}

    def Cylinder "lid" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"]
    )
    {{
        uniform token axis = "Z"
        double radius = {lid_radius}
        double height = {lid_height}
        float3[] extent = [({nlr}, {nlr}, {nlh}), ({lid_radius}, {lid_radius}, {hlh})]
        double3 xformOp:translate = (0, 0, {lid_z})
        uniform token[] xformOpOrder = ["xformOp:translate"]
        rel material:binding = </Box/Looks/Clear>
        rel material:binding:physics = </Box/Looks/Grip> (
            bindMaterialAs = "weakerThanDescendants"
        )
    }}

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
                uniform asset info:mdl:sourceAsset = @OmniSurface.mdl@
                uniform token info:mdl:sourceAsset:subIdentifier = "OmniSurface"
                color3f inputs:diffuse_reflection_color = (1, 1, 1)
                float inputs:diffuse_reflection_weight = 1
                float inputs:metalness = 0
                bool inputs:enable_specular_transmission = 1
                float inputs:specular_transmission_weight = 1
                float inputs:specular_reflection_ior = 1.5
                float inputs:specular_reflection_roughness = {roughness}
                float inputs:specular_reflection_weight = 1
                bool inputs:thin_walled = 1
                token outputs:out (
                    renderType = "material"
                )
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


def box_usda(
    box: BoxSpec,
    mass_kg: float,
    static_friction: float = 1.0,
    dynamic_friction: float = 0.8,
    roughness: float = 0.15,
) -> str:
    """USDA text of one box. The clear material follows the workshop's vial (OmniSurface, thin-walled
    transmission); it needs ``enable_translucency`` in the render settings, as the workshop's task env sets."""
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
    )


def write_box_usda(path: Path, box: BoxSpec, mass_kg: float, **kwargs: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(box_usda(box, mass_kg, **kwargs))
    return path
