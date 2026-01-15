"""Generate evaluation report in markdown format."""

from typing import Dict
from pathlib import Path
import json
from datetime import datetime


def generate_report(results: Dict[str, Dict[str, float]], 
                   output_path: str,
                   title: str = "RAG System Evaluation Report"):
    """
    Generate markdown evaluation report.
    
    Args:
        results: Dictionary mapping configuration names to metrics
        output_path: Path to save report
        title: Report title
    """
    report_lines = []
    
    # Header
    report_lines.append(f"# {title}\n")
    report_lines.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    report_lines.append("---\n")
    
    # Overview
    report_lines.append("## Overview\n")
    report_lines.append(f"This report compares {len(results)} different retrieval configurations ")
    report_lines.append("using standard information retrieval metrics.\n")
    
    # Metrics explanation
    report_lines.append("## Metrics\n")
    report_lines.append("- **MRR (Mean Reciprocal Rank)**: Measures how quickly the first relevant document appears\n")
    report_lines.append("- **nDCG@k**: Normalized Discounted Cumulative Gain at position k, measures ranking quality\n")
    report_lines.append("- **Precision@k**: Proportion of relevant documents in top-k results\n")
    report_lines.append("- **Recall@k**: Proportion of all relevant documents found in top-k results\n")
    
    # Results table
    report_lines.append("\n## Results Comparison\n")
    
    # Get all metric names
    all_metrics = set()
    for config_metrics in results.values():
        all_metrics.update(config_metrics.keys())
    
    metric_names = sorted(all_metrics)
    
    # Create table header
    header = "| Configuration | " + " | ".join(metric_names) + " |"
    separator = "|" + "|".join(["---"] * (len(metric_names) + 1)) + "|"
    
    report_lines.append(header)
    report_lines.append(separator)
    
    # Add rows
    for config_name, metrics in results.items():
        row = f"| {config_name} |"
        for metric_name in metric_names:
            value = metrics.get(metric_name, 0.0)
            row += f" {value:.4f} |"
        report_lines.append(row)
    
    # Best configuration
    report_lines.append("\n## Best Configurations\n")
    
    for metric_name in metric_names:
        best_config = max(results.items(), key=lambda x: x[1].get(metric_name, 0.0))
        best_value = best_config[1].get(metric_name, 0.0)
        report_lines.append(f"- **{metric_name}**: {best_config[0]} ({best_value:.4f})")
    
    # Detailed results
    report_lines.append("\n## Detailed Results\n")
    
    for config_name, metrics in results.items():
        report_lines.append(f"\n### {config_name}\n")
        report_lines.append("```")
        for metric_name, value in sorted(metrics.items()):
            report_lines.append(f"{metric_name:20s}: {value:.4f}")
        report_lines.append("```")
    
    # Recommendations
    report_lines.append("\n## Recommendations\n")
    
    # Find best overall configuration (based on nDCG@10 or MRR)
    best_by_ndcg = max(results.items(), 
                       key=lambda x: x[1].get("ndcg@10", x[1].get("ndcg@5", 0.0)))
    best_by_mrr = max(results.items(), key=lambda x: x[1].get("mrr", 0.0))
    
    report_lines.append(f"- **Best for ranking quality (nDCG)**: {best_by_ndcg[0]}")
    report_lines.append(f"- **Best for finding first relevant result (MRR)**: {best_by_mrr[0]}")
    
    if "Hybrid (RRF)" in results:
        hybrid_metrics = results["Hybrid (RRF)"]
        report_lines.append(f"\n**Hybrid retrieval** combines the strengths of both dense and sparse retrieval:")
        report_lines.append(f"- MRR: {hybrid_metrics.get('mrr', 0.0):.4f}")
        report_lines.append(f"- nDCG@10: {hybrid_metrics.get('ndcg@10', 0.0):.4f}")
    
    # Write report
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    
    print(f"\nEvaluation report saved to {output_path}")


if __name__ == "__main__":
    # Test report generation
    test_results = {
        "Dense Only": {"mrr": 0.75, "ndcg@5": 0.68, "ndcg@10": 0.72},
        "Sparse Only": {"mrr": 0.70, "ndcg@5": 0.65, "ndcg@10": 0.69},
        "Hybrid (RRF)": {"mrr": 0.82, "ndcg@5": 0.76, "ndcg@10": 0.80}
    }
    
    generate_report(test_results, "test_report.md")
    print("Test report generated!")
