# main.py
from network_intrusion_pipeline import train_and_evaluate_model as train_network
from malware_pipeline import train_malware_model
from log_analysis_pipeline import train_log_model

def main(model="RF", pipeline="all"):
    if pipeline in ("all","network"):
        try:
            train_network(model_choice=model)
        except Exception as e:
            print("Network training failed:", e)
    if pipeline in ("all","malware"):
        try:
            train_malware_model(model_choice=model)
        except Exception as e:
            print("Malware training failed:", e)
    if pipeline in ("all","logs"):
        try:
            train_log_model()
        except Exception as e:
            print("Log training failed:", e)

if __name__ == "__main__":
    main()
