import re

def classify_attack(row):
    family = str(row.get("Family", "")).lower()
    flag = str(row.get("Flag", "")).lower()
    app = str(row.get("Application Layer Data", "")).lower()
    threat = str(row.get("Threat Level", "")).lower()
    port = str(row.get("Port", "")).lower()
    anomaly = float(row.get("Anomaly Score", 0))
    label = str(row.get("Label", "")).lower()
    if "wannacry" in family or "ransom" in family:
        return "Ransomware (WannaCry)"

    if "sql" in family or "select" in app or "union" in app or "sqlmap" in app:
        return "SQL Injection"

    if "/exploit" in app or "malicious" in app:
        return "Exploit Delivery"


    if "phish" in family or "credential" in app:
        return "Phishing Attack"

   
    if family in ["ddos", "dos"] or (flag == "syn" and anomaly > 0.7):
        return "DDoS Attack"

   
    if flag in ["syn", "ack"] and int(row.get("Number of Packets", 2)) <= 2:
        return "Port Scan / Reconnaissance"

  
    if "unauthorized" in app or "failed" in app:
        return "Brute Force Attack"

   
  
    if "zero-day" in threat:
        return "Zero-Day Exploit"

    
    if label == "attack detected":
        return "Unclassified Attack"

    return "Benign / Normal"
