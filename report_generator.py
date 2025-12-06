import datetime

def generate_forensic_report(filename, model_used, attack_counts, sample_df=None):
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    report = f"""
# INCIDENT ANALYSIS REPORT
-----------------------------------------
Analysis Date/Time: {now}
Evidence File: {filename}
Model Used: {model_used}

-----------------------------------------
## NETWORK ANALYSIS SUMMARY
{attack_counts.get('network', {}).get('summary', attack_counts.get('network', {}).get('error'))}

-----------------------------------------
## MALWARE ANALYSIS SUMMARY
{attack_counts.get('malware', {}).get('summary', attack_counts.get('malware', {}).get('error'))}

-----------------------------------------
## LOG / ANOMALY ANALYSIS SUMMARY
{attack_counts.get('logs', {}).get('summary', attack_counts.get('logs', {}).get('error'))}
"""

    # ---------------------------
    # Attack Type Summary
    # ---------------------------
    if sample_df is not None and "attack_type" in sample_df.columns:
        dist = sample_df["attack_type"].value_counts().to_dict()

        report += """
-----------------------------------------
## ATTACK TYPE SUMMARY
"""
        for attack, count in dist.items():
            report += f"- {attack}: {count}\n"

    report += """
-----------------------------------------
## REMARKS
This automated analysis consolidates results from multiple AI models:
- Network Intrusion Classification
- Malware Detection
- Log / Anomaly Detection
- Attack Pattern Classification

Human analysts should validate critical alerts.

-----------------------------------------
## DISCLAIMER
This is an automated machine-generated report.
It may contain inaccuracies. Always verify findings manually.
"""

    return report
