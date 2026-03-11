#!/usr/bin/env python3
"""
Ribo-seq metagene plots by reading frame (0/1/2) from:
- genome BAM
- BED12 transcript models with CDS (thickStart/thickEnd)
- P-site offset file (read_length -> offset), anchored at 5' or 3' end

Anchor conventions implemented:
  --anchor 5p : P-site = 5' end + offset
  --anchor 3p : P-site = 3' end - offset
Where 5'/3' ends are defined in read orientation (strand-aware):
  + strand read: 5' = reference_start, 3' = reference_end-1
  - strand read: 5' = reference_end-1, 3' = reference_start

Outputs:
- <prefix>.start_metagene_counts.tsv
- <prefix>.stop_metagene_counts.tsv
- <prefix>.start_metagene_by_frame.png
- <prefix>.stop_metagene_by_frame.png
"""

import argparse
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import pysam
import matplotlib.pyplot as plt


@dataclass(frozen=True)
class TxInfo:
    tx_id: str
    chrom: str
    strand: str
    cds_len: int


@dataclass(frozen=True)
class CdsInterval:
    chrom: str
    start: int          # 0-based, inclusive
    end: int            # 0-based, exclusive
    tx_id: str
    strand: str         # '+' or '-'
    cds_offset: int     # CDS position at interval start in transcript 5'->3' direction (0-based)
    cds_len: int        # total CDS length for this transcript


def parse_offsets(path: str) -> Dict[int, int]:
    """
    Parse P-site offsets file.
    Expected: at least 2 columns: length offset
    Allows whitespace or tab; ignores comments and blank lines.
    """
    offsets: Dict[int, int] = {}
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            L = int(parts[0])
            off = int(parts[1])
            offsets[L] = off
    if not offsets:
        raise ValueError(f"No offsets found in {path}")
    return offsets


def parse_bed12_build_cds_intervals(
    bed12_path: str,
    bin_size: int = 1000
) -> Tuple[Dict[str, Dict[int, List[CdsInterval]]], Dict[str, TxInfo]]:
    """
    Build a binned index of CDS intervals from BED12.

    BED12 columns:
    chrom chromStart chromEnd name score strand thickStart thickEnd itemRgb blockCount blockSizes blockStarts

    We intersect exons with [thickStart, thickEnd) to get CDS pieces.
    Then we assign cds_offset along spliced CDS (5'->3' transcript direction).
    """
    bins: Dict[str, Dict[int, List[CdsInterval]]] = {}
    tx_infos: Dict[str, TxInfo] = {}

    def add_interval(iv: CdsInterval):
        chrom_bins = bins.setdefault(iv.chrom, {})
        b0 = iv.start // bin_size
        b1 = (iv.end - 1) // bin_size
        for b in range(b0, b1 + 1):
            chrom_bins.setdefault(b, []).append(iv)

    with open(bed12_path, "r") as f:
        for line_no, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line or line.startswith(("#", "track", "browser")):
                continue
            parts = line.split("\t")
            if len(parts) < 12:
                raise ValueError(f"BED12 requires 12 columns. Line {line_no} has {len(parts)}.")

            chrom = parts[0]
            chrom_start = int(parts[1])
            chrom_end = int(parts[2])
            tx_id = parts[3]
            strand = parts[5]
            thick_start = int(parts[6])
            thick_end = int(parts[7])
            block_count = int(parts[9])
            block_sizes = [int(x) for x in parts[10].rstrip(",").split(",")]
            block_starts = [int(x) for x in parts[11].rstrip(",").split(",")]

            if strand not in ("+", "-"):
                continue

            # No CDS
            if thick_end <= thick_start:
                continue

            if len(block_sizes) != block_count or len(block_starts) != block_count:
                raise ValueError(f"BlockCount mismatch on line {line_no} for {tx_id}")

            # CDS pieces = exon ∩ [thickStart, thickEnd)
            cds_pieces: List[Tuple[int, int]] = []
            for i in range(block_count):
                ex_start = chrom_start + block_starts[i]
                ex_end = ex_start + block_sizes[i]
                ov_start = max(ex_start, thick_start)
                ov_end = min(ex_end, thick_end)
                if ov_end > ov_start:
                    cds_pieces.append((ov_start, ov_end))

            if not cds_pieces:
                continue

            # Order in transcript direction (5'->3')
            if strand == "+":
                cds_pieces.sort(key=lambda x: x[0])
            else:
                cds_pieces.sort(key=lambda x: x[0], reverse=True)

            cds_len = sum(e - s for s, e in cds_pieces)
            tx_infos[tx_id] = TxInfo(tx_id=tx_id, chrom=chrom, strand=strand, cds_len=cds_len)

            # Assign cds_offset for each piece
            offset = 0
            for s, e in cds_pieces:
                iv = CdsInterval(
                    chrom=chrom, start=s, end=e, tx_id=tx_id,
                    strand=strand, cds_offset=offset, cds_len=cds_len
                )
                add_interval(iv)
                offset += (e - s)

    # Sort intervals per bin (small speed-up)
    for chrom in bins:
        for b in bins[chrom]:
            bins[chrom][b].sort(key=lambda iv: iv.start)

    if not tx_infos:
        raise ValueError("No CDS-bearing transcripts parsed from BED12 (check thickStart/thickEnd).")

    return bins, tx_infos


def psite_genomic_pos(read: pysam.AlignedSegment, offset: int, anchor: str = "3p") -> Optional[int]:
    """
    Compute P-site genomic position (0-based) using either:
      - anchor='5p': P = 5' end + offset
      - anchor='3p': P = 3' end - offset   (offset is distance from 3' end back to P-site)

    Uses aligned reference coordinates:
      left  = reference_start
      right = reference_end - 1

    Read orientation:
      + strand read (not reverse): 5' = left,  3' = right
      - strand read (reverse):     5' = right, 3' = left
    """
    if read.is_unmapped:
        return None
    if read.reference_start is None or read.reference_end is None:
        return None

    left = read.reference_start
    right = read.reference_end - 1

    if anchor == "5p":
        if not read.is_reverse:
            return left + offset
        else:
            return right - offset

    if anchor == "3p":
        if not read.is_reverse:
            return right - offset
        else:
            return left + offset

    raise ValueError("anchor must be '5p' or '3p'")


def map_psite_to_cds_pos(
    chrom_bins: Dict[str, Dict[int, List[CdsInterval]]],
    chrom: str,
    pos: int,
    bin_size: int = 1000,
    mode: str = "first"
) -> List[Tuple[str, int, int, str]]:
    """
    Map genomic position -> list of (tx_id, cds_pos, cds_len, strand) for transcripts whose CDS includes pos.
    mode:
      - "first": return at most 1 mapping (first found)
      - "all": return all mappings
    """
    if chrom not in chrom_bins:
        return []

    b = pos // bin_size
    candidates = chrom_bins[chrom].get(b, [])
    hits: List[Tuple[str, int, int, str]] = []

    for iv in candidates:
        if iv.start <= pos < iv.end:
            if iv.strand == "+":
                cds_pos = iv.cds_offset + (pos - iv.start)
            else:
                cds_pos = iv.cds_offset + ((iv.end - 1) - pos)
            hits.append((iv.tx_id, cds_pos, iv.cds_len, iv.strand))
            if mode == "first":
                break

    return hits


def plot_metagene(counts: np.ndarray, positions: np.ndarray, title: str, out_png: str):
    """
    counts shape: (3, N), positions shape: (N,)
    """
    plt.figure()
    for frame in (0, 1, 2):
        plt.plot(positions, counts[frame], label=f"frame {frame}")
    plt.axvline(0, linestyle="--")
    plt.xlabel("Position (nt)")
    plt.ylabel("P-site counts")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def main():
    ap = argparse.ArgumentParser(
        description="Metagene plots for all 3 reading frames from genome BAM + BED12 + P-site offsets."
    )
    ap.add_argument("--bam", required=True, help="Genome-aligned BAM (indexed .bai recommended).")
    ap.add_argument("--bed12", required=True, help="BED12 transcript models with CDS (thickStart/thickEnd).")
    ap.add_argument("--offsets", required=True, help="P-site offsets file: read_length offset.")
    ap.add_argument("--anchor", choices=["5p", "3p"], default="3p",
                    help="Offset anchor. 3p means offset is distance from 3' end back to P-site.")
    ap.add_argument("--out_prefix", default="out", help="Output prefix for files.")
    ap.add_argument("--map_mode", choices=["first", "all"], default="first",
                    help="If P-site overlaps multiple CDS models: count first match or all matches.")
    ap.add_argument("--bin_size", type=int, default=1000, help="Genome bin size for interval index.")
    ap.add_argument("--min_mapq", type=int, default=10, help="Minimum MAPQ to include read.")
    ap.add_argument("--start_window", default="-10,100", help="Start window as 'L,R' (nt), e.g. -10,100.")
    ap.add_argument("--stop_window", default="-100,10", help="Stop window as 'L,R' (nt), e.g. -100,10.")
    ap.add_argument("--lengths", default="", help="Optional read lengths to include, e.g. '28-32,34'.")
    args = ap.parse_args()

    offsets = parse_offsets(args.offsets)
    chrom_bins, _tx_infos = parse_bed12_build_cds_intervals(args.bed12, bin_size=args.bin_size)

    def parse_window(s: str) -> Tuple[int, int]:
        a, b = s.split(",")
        L = int(a.strip())
        R = int(b.strip())
        if R < L:
            raise ValueError("Window must be L,R with R>=L.")
        return L, R

    start_L, start_R = parse_window(args.start_window)
    stop_L, stop_R = parse_window(args.stop_window)

    start_positions = np.arange(start_L, start_R + 1, dtype=int)
    stop_positions = np.arange(stop_L, stop_R + 1, dtype=int)

    start_counts = np.zeros((3, start_positions.size), dtype=np.int64)
    stop_counts = np.zeros((3, stop_positions.size), dtype=np.int64)

    allowed_lengths = None
    if args.lengths.strip():
        allowed = set()
        for part in args.lengths.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                lo, hi = part.split("-")
                lo, hi = int(lo), int(hi)
                for L in range(lo, hi + 1):
                    allowed.add(L)
            else:
                allowed.add(int(part))
        allowed_lengths = allowed

    bam = pysam.AlignmentFile(args.bam, "rb")

    n_reads = 0
    n_used = 0
    n_mapped_cds = 0

    for read in bam.fetch(until_eof=True):
        n_reads += 1
        if read.is_unmapped or read.mapping_quality < args.min_mapq:
            continue
        if read.is_secondary or read.is_supplementary:
            continue
        if read.query_sequence is None:
            continue

        read_len = read.query_length
        if read_len is None:
            continue
        if allowed_lengths is not None and read_len not in allowed_lengths:
            continue

        if read_len not in offsets:
            continue
        off = offsets[read_len]

        p = psite_genomic_pos(read, off, anchor=args.anchor)
        if p is None:
            continue

        chrom = bam.get_reference_name(read.reference_id)

        hits = map_psite_to_cds_pos(
            chrom_bins=chrom_bins,
            chrom=chrom,
            pos=p,
            bin_size=args.bin_size,
            mode=args.map_mode
        )
        if not hits:
            continue

        n_used += 1

        for (_tx_id, cds_pos, cds_len, _strand) in hits:
            if cds_pos < 0 or cds_pos >= cds_len:
                continue

            frame = cds_pos % 3

            # start-relative: CDS start is position 0
            rel_start = cds_pos
            if start_L <= rel_start <= start_R:
                start_counts[frame, rel_start - start_L] += 1

            # stop-relative: CDS stop is last base (cds_len-1)
            rel_stop = cds_pos - (cds_len - 1)
            if stop_L <= rel_stop <= stop_R:
                stop_counts[frame, rel_stop - stop_L] += 1

            n_mapped_cds += 1

    bam.close()

    # Save TSVs
    start_df = pd.DataFrame({
        "pos": start_positions,
        "frame0": start_counts[0],
        "frame1": start_counts[1],
        "frame2": start_counts[2],
        "total": start_counts.sum(axis=0)
    })
    stop_df = pd.DataFrame({
        "pos": stop_positions,
        "frame0": stop_counts[0],
        "frame1": stop_counts[1],
        "frame2": stop_counts[2],
        "total": stop_counts.sum(axis=0)
    })

    start_tsv = f"{args.out_prefix}.start_metagene_counts.tsv"
    stop_tsv = f"{args.out_prefix}.stop_metagene_counts.tsv"
    start_df.to_csv(start_tsv, sep="\t", index=False)
    stop_df.to_csv(stop_tsv, sep="\t", index=False)

    # Plots
    plot_metagene(
        counts=start_counts,
        positions=start_positions,
        title=f"Start metagene by frame (anchor={args.anchor})",
        out_png=f"{args.out_prefix}.start_metagene_by_frame.png"
    )
    plot_metagene(
        counts=stop_counts,
        positions=stop_positions,
        title=f"Stop metagene by frame (anchor={args.anchor})",
        out_png=f"{args.out_prefix}.stop_metagene_by_frame.png"
    )

    # Quick run stats
    print("Done.")
    print(f"Anchor:             {args.anchor}")
    print(f"Reads seen:         {n_reads}")
    print(f"Reads used:         {n_used}  (passed filters + had offset + mapped to CDS model)")
    print(f"CDS mappings counted:{n_mapped_cds}  (may exceed reads if --map_mode=all)")
    print(f"Wrote: {start_tsv}")
    print(f"Wrote: {stop_tsv}")
    print(f"Wrote: {args.out_prefix}.start_metagene_by_frame.png")
    print(f"Wrote: {args.out_prefix}.stop_metagene_by_frame.png")


if __name__ == "__main__":
    main()