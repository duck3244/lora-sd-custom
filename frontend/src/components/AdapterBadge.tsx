import clsx from "clsx";

const KIND_COLORS: Record<string, string> = {
  lora: "bg-sky-900 text-sky-200",
  loha: "bg-violet-900 text-violet-200",
  lokr: "bg-fuchsia-900 text-fuchsia-200",
};

/** Small pill describing a trained adapter: kind (+ arch when SDXL). */
export default function AdapterBadge({ kind, arch }: { kind: string; arch?: string | null }) {
  return (
    <span className="inline-flex items-center gap-1">
      <span
        className={clsx(
          "inline-block px-2 py-0.5 rounded text-xs font-medium uppercase tracking-wide",
          KIND_COLORS[kind] ?? "bg-slate-800 text-slate-300",
        )}
      >
        {kind}
      </span>
      {arch && arch !== "sd15" && (
        <span className="inline-block px-1.5 py-0.5 rounded text-[10px] font-medium uppercase bg-amber-900 text-amber-200">
          {arch}
        </span>
      )}
    </span>
  );
}
