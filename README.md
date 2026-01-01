# 🛍️ Mall Customer Segmentation using K-Means Clustering

## 📖 Project Description

This project demonstrates a **professional implementation of unsupervised machine learning** to segment mall customers into meaningful groups using **K-Means Clustering**. The objective is to understand customer behavior patterns based on numerical features and group similar customers together without using predefined labels.

Customer segmentation is a crucial business use case in retail analytics. By identifying distinct customer clusters, businesses can design **personalized marketing strategies**, improve customer retention, and optimize decision-making.

---

## 🧠 About K-Means Clustering

**K-Means** is an unsupervised machine learning algorithm that partitions data into *K* distinct clusters based on feature similarity.

In this project:

* The algorithm assigns customers to clusters by minimizing **intra-cluster distance**.
* Data is first scaled to ensure fair distance computation.
* Multiple cluster values were evaluated.
* The **optimal number of clusters (K = 6)** was selected using the **Silhouette Score**, ensuring well-separated and meaningful clusters.

✔ Final Silhouette Score achieved: **~0.66**, indicating good clustering performance.

---

## 🔍 Machine Learning Workflow

1. Data loading and exploration
2. Handling categorical variables using encoding
3. Feature scaling using `StandardScaler`
4. Model training with K-Means Clustering
5. Cluster evaluation using Silhouette Score
6. Visualization of customer segments (2D & 3D)
7. Saving trained models and preprocessing objects

---

## 📂 Dataset Information

* **Dataset Name:** Mall Customers Dataset
* **File:** `mall_customers.csv`
* **Description:** Contains customer-related features such as demographics and spending behavior used for clustering analysis.

---

## 📊 Visualizations

All visual outputs are automatically saved in the `output/` directory:

* Pairplot showing cluster separation
* Cleaned cluster visualization
* 3D cluster visualization for deeper insights

---

## 🗂️ Project Structure

```
Mall_Customer_Project/
│
├── clustering.py              # Main clustering script
├── mall_customers.csv         # Dataset
├── requirements.txt           # Project dependencies
├── README.md                  # Project documentation
│
├── models/                    # Saved models & preprocessors
│   ├── best_kmeans_model.pkl
│   ├── scaler.pkl
│   └── label_encoder.pkl
│
├── output/                    # Generated visualizations
│   ├── Pairplot_Clusters.png
│   ├── Cleaned_with_clusters.png
│   └── 3D_Cluster_Visualization.png
│
└── venv/                      # Virtual environment
```

---

## 🧰 Tools & Technologies Used

* **Python**
* **Pandas & NumPy** – Data manipulation
* **Matplotlib & Seaborn** – Data visualization
* **Scikit-learn** – Machine learning & evaluation

---

## ▶️ How to Run the Project

1. Clone the repository
2. Install required libraries:

   ```bash
   pip install -r requirements.txt
   ```
3. Execute the script:

   ```bash
   python clustering.py
   ```

---

## 👩‍💻 Author

**Inderpreet Kaur**
Aspiring Data Scientist | Machine Learning Enthusiast   

📧 Email: inderpreetkaur0649@gmail.com   
🔗 LinkedIn: https://www.linkedin.com/in/inderpreet-kaur-613b1437b/      

I am passionate about applying machine learning techniques to solve real-world problems. This project reflects my practical understanding of **unsupervised learning, clustering algorithms, data preprocessing, and model evaluation**, and is part of my growing data science portfolio.

---

## 📌 Disclaimer

This project is created for **educational and portfolio purposes** to demonstrate hands-on experience with machine learning workflows.

⭐ If you find this project useful, feel free to star the repository or suggest improvements.
