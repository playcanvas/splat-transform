import fs from 'node:fs';

// Dawn can miss an NVIDIA adapter in a headless session even when the Linux
// driver sees it. Check the driver independently of Dawn's adapter list.
const getGpuSelectionWarning = (
    info: Pick<GPUAdapterInfo, 'vendor' | 'description'> | undefined,
    adapterName?: string,
    platform = process.platform
): string | undefined => {
    if (platform !== 'linux' || adapterName || !info?.vendor || /nvidia/i.test(info.vendor)) {
        return;
    }

    try {
        if (fs.readdirSync('/proc/driver/nvidia/gpus').length > 0) {
            return (
                `WebGPU selected ${info.description || info.vendor} automatically, but the NVIDIA driver also reports a GPU. ` +
                'Run --list-gpus and use -g <index> to select it. If missing, check Vulkan driver access in this session.'
            );
        }
    } catch {
        // The driver may be absent or /proc restricted. Never block a conversion.
    }
};

export { getGpuSelectionWarning };
