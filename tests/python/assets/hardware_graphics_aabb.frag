#version 460
#extension GL_EXT_ray_query : require
// glslc --target-env=vulkan1.2 -O hardware_graphics_aabb.frag -o hardware_graphics_aabb.frag.spv
layout(set = 0, binding = 0) uniform accelerationStructureEXT scene;
layout(set = 0, binding = 1, std430) readonly buffer Boxes { float bounds[]; };
layout(location = 0) out vec4 result;
void main() {
    vec3 origin = vec3(2.0 * floor(gl_FragCoord.x), 0.0, 0.0);
    rayQueryEXT query;
    rayQueryInitializeEXT(query, scene, 0, 255, origin, 0.01, vec3(0, 0, 1), 4.0);
    while (rayQueryProceedEXT(query)) {
        if (rayQueryGetIntersectionTypeEXT(query, false) != gl_RayQueryCandidateIntersectionAABBEXT)
            continue;
        int i = 6 * rayQueryGetIntersectionPrimitiveIndexEXT(query, false);
        // Test the near face. Hardware can report conservative bounds.
        if (origin.x >= bounds[i] && origin.x <= bounds[i+3] &&
            origin.y >= bounds[i+1] && origin.y <= bounds[i+4])
            rayQueryGenerateIntersectionEXT(query, bounds[i+2]);
    }
    result = vec4(-1.0);
    if (rayQueryGetIntersectionTypeEXT(query, true) == gl_RayQueryCommittedIntersectionGeneratedEXT)
        result = vec4(rayQueryGetIntersectionTEXT(query, true),
                      rayQueryGetIntersectionPrimitiveIndexEXT(query, true),
                      rayQueryGetIntersectionInstanceCustomIndexEXT(query, true), 1.0);
}
