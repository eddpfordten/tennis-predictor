"""Run every pipeline stage in order: data -> features -> model -> interpretation -> holdout."""
import data_preparation
import feature_engineering
import model_interpretation
import model_training
import prediction

if __name__ == "__main__":
    for title, step in [("Module 1: Data preparation", data_preparation.run),
                        ("Module 2: Feature engineering", feature_engineering.run),
                        ("Module 3: Model training", model_training.run),
                        ("Module 4: Model interpretation", model_interpretation.run),
                        ("Module 5: Holdout prediction challenge", prediction.run)]:
        print(f"\n=== {title} ===")
        step()
    print("\nDone. Launch the app with:  streamlit run streamlit_app.py")
