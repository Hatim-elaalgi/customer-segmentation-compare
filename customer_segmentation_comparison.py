import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier as SklearnKNN
from sklearn.linear_model import LogisticRegression as SklearnLogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import cross_val_score

class CustomKNN:
    def __init__(self, k=5):
        self.k = k
        
    def fit(self, X, y):
        self.X_train = np.array(X)
        self.y_train = np.array(y)
        
    def euclidean_distance(self, x1, x2):
        return np.sqrt(np.sum((x1 - x2) ** 2))
    
    def predict(self, X):
        predictions = []
        for x in X:
            # Calculer les distances avec tous les points d'entraînement
            distances = [self.euclidean_distance(x, x_train) for x_train in self.X_train]
            
            # Obtenir les indices des k plus proches voisins
            k_indices = np.argsort(distances)[:self.k]
            
            # Obtenir les labels des k plus proches voisins
            k_nearest_labels = [self.y_train[i] for i in k_indices]
            
            # Prédire la classe majoritaire
            most_common = max(set(k_nearest_labels), key=k_nearest_labels.count)
            predictions.append(most_common)
            
        return np.array(predictions)

class CustomLogisticRegression:
    def __init__(self, learning_rate=0.01, n_iterations=1000):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None
        self.classes_ = None
        
    def softmax(self, z):
        exp = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp / np.sum(exp, axis=1, keepdims=True)
    
    def fit(self, X, y):
        self.classes_ = np.unique(y)
        n_samples, n_features = X.shape
        n_classes = len(self.classes_)
        
        # Initialiser les poids et le biais
        self.weights = np.zeros((n_features, n_classes))
        self.bias = np.zeros(n_classes)
        
        # Convertir y en one-hot encoding
        y_encoded = np.zeros((n_samples, n_classes))
        for idx, label in enumerate(y):
            y_encoded[idx, np.where(self.classes_ == label)[0]] = 1
        
        # Gradient descent
        for _ in range(self.n_iterations):
            # Forward propagation
            z = np.dot(X, self.weights) + self.bias
            y_pred = self.softmax(z)
            
            # Backward propagation
            dz = y_pred - y_encoded
            dw = (1 / n_samples) * np.dot(X.T, dz)
            db = (1 / n_samples) * np.sum(dz, axis=0)
            
            # Mettre à jour les paramètres
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db
    
    def predict(self, X):
        z = np.dot(X, self.weights) + self.bias
        y_pred = self.softmax(z)
        return self.classes_[np.argmax(y_pred, axis=1)]

def create_customer_segments(row):
    if row['Sales'] > 200 and row['Click_Count'] > 30:
        return 'high_value_loyal'
    elif row['Sales'] > 200:
        return 'big_spenders'
    elif row['Click_Count'] > 30:
        return 'frequent_buyers'
    else:
        return 'occasional_buyers'

def prepare_features(df):
    customer_metrics = df.groupby('Customer_Id').agg({
        'Sales': 'mean',
        'Quantity': 'sum',
        'Click_Count': 'mean',
        'Session_Duration_Seconds': 'mean',
        'Discount': 'mean'
    }).reset_index()
    
    customer_metrics['segment'] = customer_metrics.apply(create_customer_segments, axis=1)
    return customer_metrics

def plot_confusion_matrix(y_true, y_pred, title):
    plt.figure(figsize=(10, 8))
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(title)
    plt.xlabel('Prédictions')
    plt.ylabel('Valeurs Réelles')
    plt.tight_layout()
    plt.show()

def plot_3d_clusters(X, y, title):
    # S'assurer que toutes les valeurs sont positives
    X_positive = np.abs(X)
    
    # Créer une figure qui s'adapte à l'écran
    plt.style.use('default')
    # Obtenir la taille de l'écran
    screen_dpi = plt.rcParams['figure.dpi']
    screen_size = [8, 6]  # Taille par défaut plus conservative
    
    # Calculer la taille de la figure en pouces
    fig_width = min(screen_size[0], 15)  # Max 15 pouces de large
    fig_height = min(screen_size[1], 10)  # Max 10 pouces de haut
    
    fig = plt.figure(figsize=(fig_width, fig_height), dpi=screen_dpi)
    ax = fig.add_subplot(111, projection='3d', computed_zorder=False)
    
    # Couleurs très distinctes et vives
    colors = {
        'high_value_loyal': '#FF0000',     # Rouge vif
        'big_spenders': '#00FF00',         # Vert vif
        'frequent_buyers': '#0000FF',       # Bleu vif
        'occasional_buyers': '#FFD700'      # Or
    }
    
    # Améliorer l'apparence des points
    marker_size = 100  # Réduit pour éviter la surcharge
    alpha = 0.7
    
    # Ajouter des annotations pour chaque segment
    annotations = {
        'high_value_loyal': 'Clients Fidèles à Haute Valeur',
        'big_spenders': 'Gros Dépensiers',
        'frequent_buyers': 'Acheteurs Fréquents',
        'occasional_buyers': 'Acheteurs Occasionnels'
    }
    
    # Tracer les points pour chaque segment
    for segment in np.unique(y):
        mask = y == segment
        scatter = ax.scatter(X_positive[mask, 0],    # Sales (toujours positif)
                           X_positive[mask, 2],      # Click_Count (toujours positif)
                           X_positive[mask, 1],      # Quantity (toujours positif)
                           c=colors[segment],
                           s=marker_size,
                           label=annotations[segment],
                           alpha=alpha,
                           edgecolors='white',
                           linewidth=0.8,
                           zorder=2)
        
        # Calculer le centre du cluster
        if np.sum(mask) > 0:
            center_x = np.mean(X_positive[mask, 0])
            center_y = np.mean(X_positive[mask, 2])
            center_z = np.mean(X_positive[mask, 1])
            
            # Ajouter une étoile au centre du cluster
            ax.plot([center_x], [center_y], [center_z], 
                   marker='*', 
                   markersize=15, 
                   color=colors[segment],
                   alpha=1,
                   zorder=3)
    
    # Définir les limites des axes pour n'avoir que des valeurs positives
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.set_zlim(bottom=0)
    
    # Personnaliser les axes
    ax.set_xlabel('Ventes (€)', fontsize=10, labelpad=10)
    ax.set_ylabel('Nombre de Clics', fontsize=10, labelpad=10)
    ax.set_zlabel('Quantité', fontsize=10, labelpad=10)
    
    # Ajouter des grilles sur tous les plans
    ax.grid(True, linestyle='--', alpha=0.3, zorder=1)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    
    # Améliorer le titre et la légende
    plt.title(title, fontsize=12, pad=20, fontweight='bold')
    legend = ax.legend(title="Segments de Clients", 
                      title_fontsize=10,
                      fontsize=8,
                      bbox_to_anchor=(1.15, 0.5),
                      loc='center left',
                      borderaxespad=0.,
                      framealpha=0.9,
                      edgecolor='black')
    legend.get_frame().set_facecolor('white')
    
    # Ajuster l'angle de vue
    ax.view_init(elev=30, azim=45)
    
    # Ajouter des ticks plus visibles
    ax.tick_params(axis='x', labelsize=8, pad=5)
    ax.tick_params(axis='y', labelsize=8, pad=5)
    ax.tick_params(axis='z', labelsize=8, pad=5)
    
    # Ajuster les marges
    plt.tight_layout()
    
    # Ajouter un titre descriptif
    fig.text(0.5, 0.02, 
             'Analyse de Segmentation des Clients',
             ha='center', fontsize=10, style='italic')
    
    plt.show()

def plot_model_comparison(custom_accuracy, sklearn_accuracy, model_name):
    plt.figure(figsize=(10, 6))
    bars = plt.bar(['Custom ' + model_name, 'Sklearn ' + model_name], 
                  [custom_accuracy, sklearn_accuracy],
                  color=['lightblue', 'lightgreen'])
    
    # Ajouter les valeurs sur les barres
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2%}',
                ha='center', va='bottom')
    
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.title(f'Comparaison de précision: {model_name}')
    plt.ylabel('Précision')
    plt.ylim(0, 1.1)
    plt.show()

def main():
    # Étape 1: Chargement du fichier CSV
    print("Chargement des données...")
    try:
        # Chargement du fichier CSV avec les données clients
        df = pd.read_csv('balanced_sample_1000_with_clickstream.csv')
        print(f"✓ Fichier CSV chargé avec succès")
        print(f"✓ Nombre de lignes chargées : {len(df)}")
        print(f"✓ Colonnes disponibles : {', '.join(df.columns)}")
    except FileNotFoundError:
        print("❌ ERREUR : Le fichier 'balanced_sample_1000_with_clickstream.csv' n'a pas été trouvé")
        print("Assurez-vous que le fichier est bien dans le même dossier que ce script")
        return
    except Exception as e:
        print(f"❌ ERREUR lors du chargement du fichier : {str(e)}")
        return

    # Préparation des données...
    customer_data = prepare_features(df)
    
    # Sélectionner uniquement les colonnes numériques pour la visualisation
    X_viz = customer_data[['Sales', 'Quantity', 'Click_Count']].values
    y = customer_data['segment']
    
    # Afficher le diagramme en clusters une seule fois au début
    print("\nAffichage du diagramme de segmentation des clients...")
    plot_3d_clusters(X_viz, y, 'Segmentation des Clients')
    
    # Données pour l'entraînement
    X = customer_data[['Sales', 'Quantity', 'Click_Count', 'Session_Duration_Seconds', 'Discount']]
    
    # Normaliser les données
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Split des données
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    
    # 1. Custom KNN
    print("\nTest Custom KNN...")
    custom_knn = CustomKNN(k=5)
    custom_knn.fit(X_train, y_train)
    custom_knn_pred = custom_knn.predict(X_test)
    
    print("\nRésultats Custom KNN:")
    print(f"Précision: {accuracy_score(y_test, custom_knn_pred):.2%}")
    print("\nRapport de classification:")
    print(classification_report(y_test, custom_knn_pred))
    plot_confusion_matrix(y_test, custom_knn_pred, 'Matrice de Confusion - Custom KNN')
    
    # 2. Custom Logistic Regression
    print("\nTest Custom Logistic Regression...")
    custom_lr = CustomLogisticRegression(learning_rate=0.01, n_iterations=1000)
    custom_lr.fit(X_train, y_train)
    custom_lr_pred = custom_lr.predict(X_test)
    
    print("\nRésultats Custom Logistic Regression:")
    print(f"Précision: {accuracy_score(y_test, custom_lr_pred):.2%}")
    print("\nRapport de classification:")
    print(classification_report(y_test, custom_lr_pred))
    plot_confusion_matrix(y_test, custom_lr_pred, 'Matrice de Confusion - Custom LR')
    
    # 3. Scikit-learn KNN
    print("\nTest Scikit-learn KNN...")
    sklearn_knn = SklearnKNN(n_neighbors=5)
    sklearn_knn.fit(X_train, y_train)
    sklearn_knn_pred = sklearn_knn.predict(X_test)
    
    print("\nRésultats Scikit-learn KNN:")
    print(f"Précision: {accuracy_score(y_test, sklearn_knn_pred):.2%}")
    print("\nRapport de classification:")
    print(classification_report(y_test, sklearn_knn_pred))
    plot_confusion_matrix(y_test, sklearn_knn_pred, 'Matrice de Confusion - Scikit-learn KNN')
    
    # 4. Scikit-learn Logistic Regression
    print("\nTest Scikit-learn Logistic Regression...")
    sklearn_lr = SklearnLogisticRegression(multi_class='multinomial', max_iter=1000)
    sklearn_lr.fit(X_train, y_train)
    sklearn_lr_pred = sklearn_lr.predict(X_test)
    
    print("\nRésultats Scikit-learn Logistic Regression:")
    print(f"Précision: {accuracy_score(y_test, sklearn_lr_pred):.2%}")
    print("\nRapport de classification:")
    print(classification_report(y_test, sklearn_lr_pred))
    plot_confusion_matrix(y_test, sklearn_lr_pred, 'Matrice de Confusion - Scikit-learn LR')
    
    # 5. Comparaisons finales
    print("\nCréation des graphiques de comparaison...")
    plot_model_comparison(
        accuracy_score(y_test, custom_knn_pred),
        accuracy_score(y_test, sklearn_knn_pred),
        "KNN"
    )
    plot_model_comparison(
        accuracy_score(y_test, custom_lr_pred),
        accuracy_score(y_test, sklearn_lr_pred),
        "Logistic Regression"
    )

if __name__ == "__main__":
    main()