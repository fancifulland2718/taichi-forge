"""Cold image metadata and explicit consumer seeds for Graph export."""

from taichi_forge._lib import core
from taichi_forge.lang import impl
from taichi_forge.lang._texture import Texture, TextureCollection
from taichi_forge.lang.exception import TaichiRuntimeError
from taichi_forge.types.texture_type import FORMAT2TY_CH, is_float_sampled_texture_format

from taichi_forge.graph._native_definition import NativeResourceBinding, NativeResourceReference


class SourceImageBindings:
    def __init__(self, bindings, fixed_bindings):
        self.owners = {
            name: owner
            for name, owner in fixed_bindings.items()
            if type(owner) in (Texture, TextureCollection)
        }
        self.used = set()
        self._storage_owners = set()
        self._attachment_owners = set()
        for name, owner in bindings.items():
            if not isinstance(name, str) or not name or "\0" in name:
                raise ValueError(
                    "Source binding names must be nonempty strings without NUL"
                )
            if name in fixed_bindings and fixed_bindings[name] is not owner:
                raise ValueError("Source binding conflicts with private Graph storage")
            self.owners[name] = owner
        for owner in self.owners.values():
            self._validate_owner(owner)

    @staticmethod
    def _validate_owner(owner):
        native = owner.collection if type(owner) is TextureCollection else owner.tex
        if native is None or owner._runtime_prog is not impl.get_runtime().prog:
            raise TaichiRuntimeError(
                "Source texture belongs to a retired or different runtime"
            )

    def require(self, name):
        owner = self.owners.get(name)
        if owner is None:
            raise TaichiRuntimeError(
                "AOT image needs its Texture or TextureCollection in source_bindings"
            )
        self._validate_owner(owner)
        return owner

    def require_storage(self, name, owner):
        # Qualified binding preflight runs before any resource is reconstructed.
        # Keep one image owner even when sampling precedes a later shader write.
        if self.require(name) is not owner:
            raise TaichiRuntimeError("AOT storage image source differs from its fixed launch binding")
        self._storage_owners.add(id(owner))

    def require_attachment(self, name, *, mip_level=None):
        owner = self.require(name)
        self.qualify_attachment(owner, mip_level=mip_level)
        return owner.mip_shape(0 if mip_level is None else mip_level)

    def qualify_attachment(self, owner, *, mip_level=None):
        """Qualify an exact retained attachment without inventing public names."""
        if type(owner) is not Texture:
            raise TaichiRuntimeError("AOT attachment requires a Texture, not a collection")
        self._validate_owner(owner)
        _, shape, mip_levels, _ = owner._creation_metadata
        if len(shape) != 2 or (mip_level is None and mip_levels != 1):
            raise TaichiRuntimeError("AOT graphics requires single-mip 2D attachments or an explicit color mip")
        if mip_level is not None and not 0 <= mip_level < mip_levels:
            raise TaichiRuntimeError("AOT color mip level is outside the allocated chain")
        self._attachment_owners.add(id(owner))

    def retained_attachment(self, context, owner, *, first_clear=False):
        self.qualify_attachment(owner)
        return self._image_resource(context, owner, first_clear=first_clear)

    def require_transfer(self, name):
        owner = self.require(name)
        if type(owner) is not Texture:
            raise TaichiRuntimeError("AOT image transfer requires a Texture, not a collection")
        # Integer transfer images share the existing color storage owner.
        if not is_float_sampled_texture_format(owner._creation_metadata[0]):
            self._storage_owners.add(id(owner))
        return owner

    def validate_argument(self, arch, arg):
        owner = self.require(arg.name)
        self.validate_retained_argument(arch, arg, owner)

    def validate_retained_argument(self, arch, arg, owner):
        if type(owner) not in (Texture, TextureCollection):
            raise TaichiRuntimeError("AOT image requires a Texture or TextureCollection source")
        self._validate_owner(owner)
        if arg.tag == core.ArgKind.TEXTURE_COLLECTION:
            if (
                arch not in (core.Arch.cuda, core.Arch.vulkan)
                or (arch == core.Arch.cuda and arg.field_dim != 2)
                or type(owner) is not TextureCollection
                or owner._definition.dimensions != arg.field_dim
                or tuple(arg.element_shape) != (owner._definition.image_count,)
            ):
                raise TaichiRuntimeError("AOT TextureCollection dimension/capacity differs from the Graph argument")
            return
        if type(owner) is not Texture:
            raise TaichiRuntimeError("AOT Texture argument requires a Texture source")
        fmt, shape, mip_levels, _ = owner._creation_metadata
        if len(shape) != len(arg.texture_shape):
            raise TaichiRuntimeError("AOT Texture dimension differs from the Graph kernel argument")
        if arg.tag == core.ArgKind.RWTEXTURE:
            if arch in (core.Arch.cuda, core.host_arch()):
                if len(shape) not in (2, 3) or fmt not in (core.Format.r32f, core.Format.rgba32f) or mip_levels != 1:
                    raise TaichiRuntimeError("CPU/CUDA RWTexture export requires a single-level 2D/3D r32f or rgba32f image")
            elif arch != core.Arch.vulkan:
                raise TaichiRuntimeError("AOT RWTexture Graph export requires CPU, CUDA or Vulkan")
            matches = (
                fmt == arg.texture_format
                if arg.texture_format != core.Format.unknown
                else FORMAT2TY_CH[fmt] == (arg.channel_format(), arg.num_channels)
            )
            if not matches:
                raise TaichiRuntimeError("AOT RWTexture format differs from the Graph kernel argument")
            self._storage_owners.add(id(owner))
        elif arg.tag != core.ArgKind.TEXTURE or not is_float_sampled_texture_format(fmt):
            raise TaichiRuntimeError("AOT sampled Texture requires a floating sampling format")

    def preflight(self, arch, requirements):
        # Reuse the Graph's frozen resource contracts, including aliases whose
        # writes occur after an earlier sampling kernel. No second graph walk.
        for arg in requirements:
            self.validate_argument(arch, arg)

    def resource(self, context, name, *, first_clear=False, full_overwrite=False):
        owner = self.require(name)
        if type(owner) is TextureCollection:
            if first_clear or full_overwrite:
                raise TaichiRuntimeError("AOT image clear requires a Texture, not a collection")
            result = self._collection_resource(context, owner)
        else:
            result = self._image_resource(context, owner, first_clear=first_clear, full_overwrite=full_overwrite)
        self.used.add(name)
        return result

    def _collection_resource(self, context, owner):
        if context.arch != core.Arch.vulkan and not (
            context.arch == core.Arch.cuda and owner._definition.dimensions == 2
        ):
            raise TaichiRuntimeError("AOT TextureCollection requires Vulkan or 2D CUDA textures")
        unique = {id(member): member for member in owner.members}
        for member in unique.values():
            self._validate_owner(member)
        links = owner._definition.member_links(owner.members)
        # Record all slots, including repeated members. Public consumers must
        # preserve aliases with other kernel/provider uses of the same image.
        context.resource_links(owner, links)
        if (public := context.public_resource(owner)) is not None:
            return public

        def build():
            resources = {key: self._image_resource(context, member) for key, member in unique.items()}
            return NativeResourceBinding(
                owner,
                owner._definition.native_definition(),
                resources=tuple(
                    (port, NativeResourceReference(resources[id(member)])) for port, member in links.items()
                ),
            ).lower(context)

        return context.resource_once(owner, build, policy="image_collection_members")

    def _image_resource(self, context, owner, *, first_clear=False, full_overwrite=False):
        self._validate_owner(owner)
        definition = owner._definition
        fmt, shape, mip_levels, sampler = definition.metadata
        sampled = is_float_sampled_texture_format(fmt)
        attachment = id(owner) in self._attachment_owners
        if first_clear and not attachment:
            raise TaichiRuntimeError("AOT image clear requires a qualified attachment")
        if not sampled and (context.arch != core.Arch.vulkan or not (attachment or id(owner) in self._storage_owners)):
            raise TaichiRuntimeError("AOT integer image requires a Vulkan storage-image or attachment use")
        if context.arch not in (core.host_arch(), core.Arch.cuda, core.Arch.vulkan) or (
            mip_levels != 1 and len(shape) != 2
        ):
            raise TaichiRuntimeError(
                "AOT sampled-image reconstruction requires CPU/CUDA/Vulkan; mip chains require 2D Vulkan or CUDA"
            )
        if context.arch in (core.host_arch(), core.Arch.cuda) and mip_levels == 1 and sampler != definition.basic_sampler:
            raise TaichiRuntimeError(
                "AOT sampled-image reconstruction requires a basic sampler with matching min/mag filters"
            )

        public = context.public_resource(owner)
        if public is not None:
            return public

        def build():
            ports = ("pixels",) if mip_levels == 1 else tuple(f"pixels_{i}" for i in range(mip_levels))
            # This only permits allocation without a seed. The shared native
            # recorder proves initialization along the selected control flow;
            # a conditional clear/copy cannot authorize an unconditional read.
            # A selected attachment clear affects one level. A generated
            # upload_mips operation defines the entire chain, even for a target.
            inputs = (
                context.resource_inputs.require(owner, ports)
                if (attachment and mip_levels > 1 and not full_overwrite)
                or not (first_clear or full_overwrite)
                or context.resource_inputs.has_inputs(owner) else None
            )
            resource = NativeResourceBinding(
                owner,
                definition.native_definition(storage=id(owner) in self._storage_owners, attachment=attachment),
            ).lower(context)
            if inputs is not None:
                context.initialize_native_once(
                    resource,
                    "image",
                    "upload" if mip_levels == 1 else "upload_mips",
                    parameters={} if mip_levels == 1 else dict(mip_levels=mip_levels),
                    bindings=dict(image=resource, **inputs),
                )
            return resource

        return context.resource_once(
            owner, build, policy="image_consumer_seed"
        )

    def kernel_resource(self, context, arg):
        self.validate_argument(context.arch, arg)
        return self.resource(context, arg.name)

    def retained_kernel_resource(self, context, arg, owner):
        self.validate_retained_argument(context.arch, arg, owner)
        self.used.update(name for name, source in self.owners.items() if source is owner)
        if type(owner) is TextureCollection:
            return self._collection_resource(context, owner)
        return self._image_resource(context, owner)

    def validate_used(self):
        if self.owners.keys() - self.used:
            raise ValueError(
                "source_bindings contains textures unused by the exported Graph"
            )
