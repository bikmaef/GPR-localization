# ============================================
# mapping.py - Построение эталонной карты
# ============================================

from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass
import numpy as np
import pickle
import os

from data_structures import LatentDescriptor, GeoPoint


@dataclass
class MapConfig:
    """Конфигурация карты."""
    use_faiss: bool = True
    faiss_index_type: str = "Flat"
    annoy_n_trees: int = 10
    metric: str = "euclidean"
    
    use_tsne: bool = True
    tsne_perplexity: float = 30.0
    min_cluster_size: int = 5


class ReferenceMap:
    """
    Эталонная карта подповерхностных "отпечатков".
    """
    
    def __init__(self, latent_dim: int, config: MapConfig = None):
        self.latent_dim = latent_dim
        self.config = config or MapConfig()
        self.descriptors: List[LatentDescriptor] = []
        self._index = None
        self._positions: Optional[np.ndarray] = None
        self._is_built = False
        self._vectors = None
    
    def add_descriptor(self, descriptor: LatentDescriptor):
        """Добавить дескриптор в карту."""
        self.descriptors.append(descriptor)
        self._is_built = False
    
    def add_batch(self, 
                  latent_vectors: np.ndarray,
                  positions: np.ndarray,
                  window_indices: List[Tuple[int, int]],
                  metadata_list: Optional[List[Dict]] = None):
        """Добавить батч дескрипторов."""
        n = len(latent_vectors)
        
        for i in range(n):
            pos = GeoPoint(
                x=float(positions[i, 0]),
                y=float(positions[i, 1]),
                z=float(positions[i, 2]) if positions.shape[1] > 2 else 0.0
            )
            
            desc = LatentDescriptor(
                vector=latent_vectors[i],
                position=pos,
                window_start_idx=window_indices[i][0],
                window_end_idx=window_indices[i][1],
                metadata=metadata_list[i] if metadata_list else {}
            )
            self.descriptors.append(desc)
        
        self._is_built = False
    
    def build_index(self):
        """Построить индекс для быстрого поиска."""
        if len(self.descriptors) == 0:
            raise ValueError("No descriptors to index")
        
        vectors = np.stack([d.vector for d in self.descriptors]).astype('float32')
        self._positions = np.array([
            [d.position.x, d.position.y] for d in self.descriptors
        ])
        
        if self.config.use_faiss:
            self._build_faiss_index(vectors)
        else:
            self._build_annoy_index(vectors)
        
        self._is_built = True
    
    def _build_faiss_index(self, vectors: np.ndarray):
        """Построить индекс FAISS."""
        try:
            import faiss
            
            if self.config.metric == "euclidean":
                if self.config.faiss_index_type == "Flat":
                    self._index = faiss.IndexFlatL2(self.latent_dim)
                elif self.config.faiss_index_type.startswith("IVF"):
                    nlist = int(self.config.faiss_index_type.split("IVF")[1].split(",")[0])
                    quantizer = faiss.IndexFlatL2(self.latent_dim)
                    self._index = faiss.IndexIVFFlat(quantizer, self.latent_dim, nlist)
                    self._index.train(vectors)
                elif self.config.faiss_index_type.startswith("HNSW"):
                    M = int(self.config.faiss_index_type.split("HNSW")[1])
                    self._index = faiss.IndexHNSWFlat(self.latent_dim, M)
                else:
                    self._index = faiss.IndexFlatL2(self.latent_dim)
            else:
                vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
                self._index = faiss.IndexFlatIP(self.latent_dim)
            
            self._index.add(vectors)
            self._vectors = vectors
            
        except ImportError:
            print("FAISS not installed, falling back to Annoy")
            self.config.use_faiss = False
            self._build_annoy_index(vectors)
    
    def _build_annoy_index(self, vectors: np.ndarray):
        """Построить индекс Annoy."""
        try:
            from annoy import AnnoyIndex
            
            metric = 'angular' if self.config.metric == 'cosine' else self.config.metric
            
            self._index = AnnoyIndex(self.latent_dim, metric)
            
            for i, vec in enumerate(vectors):
                self._index.add_item(i, vec)
            
            self._index.build(self.config.annoy_n_trees)
            
        except ImportError:
            print("Annoy not installed, using brute force")
            self._index = BruteForceIndex(vectors, self.config.metric)
    
    def query(self, 
             query_vector: np.ndarray,
             k: int = 5) -> List[Tuple[LatentDescriptor, float]]:
        """
        Найти k ближайших соседей.
        """
        if not self._is_built:
            self.build_index()
        
        query_vector = query_vector.astype('float32').reshape(1, -1)
        
        if self.config.metric == 'cosine' and self.config.use_faiss:
            query_vector = query_vector / np.linalg.norm(query_vector)
        
        if self.config.use_faiss:
            try:
                import faiss
                distances, indices = self._index.search(query_vector, k)
                indices = indices[0]
                distances = distances[0]
            except:
                indices, distances = self._index.get_nns_by_vector(
                    query_vector[0], k, include_distances=True
                )
        else:
            try:
                indices, distances = self._index.get_nns_by_vector(
                    query_vector[0], k, include_distances=True
                )
            except AttributeError:
                indices, distances = self._index.query(query_vector[0], k)
        
        results = []
        for idx, dist in zip(indices, distances):
            if isinstance(idx, np.ndarray):
                idx = int(idx)
            if idx >= 0 and idx < len(self.descriptors):
                results.append((self.descriptors[idx], float(dist)))
        
        return results
    
    def query_radius(self,
                    query_vector: np.ndarray,
                    radius: float) -> List[Tuple[LatentDescriptor, float]]:
        """Найти всех соседей в пределах радиуса."""
        if not self._is_built:
            self.build_index()
        
        if not self.config.use_faiss:
            raise NotImplementedError("Radius search only for FAISS")
        
        try:
            import faiss
            
            query_vector = query_vector.astype('float32').reshape(1, -1)
            if self.config.metric == 'cosine':
                query_vector = query_vector / np.linalg.norm(query_vector)
            
            lims, distances, indices = self._index.range_search(query_vector, radius)
            
            results = []
            for i in range(lims[0], lims[1]):
                idx = indices[i]
                results.append((self.descriptors[idx], float(distances[i])))
            
            return results
        except:
            return []
    
    def validate_with_tsne(self, save_path: Optional[str] = None):
        """Визуализировать карту с помощью t-SNE."""
        try:
            from sklearn.manifold import TSNE
            import matplotlib.pyplot as plt
            
            vectors = np.stack([d.vector for d in self.descriptors])
            positions = np.array([[d.position.x, d.position.y] 
                                 for d in self.descriptors])
            
            tsne = TSNE(n_components=2, perplexity=min(self.config.tsne_perplexity, len(vectors)-1))
            embedded = tsne.fit_transform(vectors)
            
            fig, axes = plt.subplots(1, 2, figsize=(14, 6))
            
            scatter1 = axes[0].scatter(positions[:, 0], positions[:, 1], 
                                      c=range(len(positions)), cmap='viridis',
                                      s=20, alpha=0.6)
            axes[0].set_xlabel('X, м')
            axes[0].set_ylabel('Y, м')
            axes[0].set_title('Пространственное распределение')
            plt.colorbar(scatter1, ax=axes[0], label='Индекс')
            
            scatter2 = axes[1].scatter(embedded[:, 0], embedded[:, 1],
                                      c=range(len(positions)), cmap='viridis',
                                      s=20, alpha=0.6)
            axes[1].set_xlabel('t-SNE 1')
            axes[1].set_ylabel('t-SNE 2')
            axes[1].set_title('Латентное пространство (t-SNE)')
            plt.colorbar(scatter2, ax=axes[1], label='Индекс')
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
            
            plt.show()
            
            return embedded
            
        except ImportError as e:
            print(f"Visualization failed: {e}")
            return None
    
    def self_test(self, k: int = 5) -> Dict[str, float]:
        """
        Самотестирование карты.
        """
        if not self._is_built:
            self.build_index()
        
        spatial_distances = []
        latent_distances = []
        
        for i, desc in enumerate(self.descriptors):
            query = desc.vector.reshape(1, -1).astype('float32')
            
            if self.config.use_faiss:
                try:
                    if self.config.metric == 'cosine':
                        query = query / np.linalg.norm(query)
                    D, I = self._index.search(query, k + 1)
                    neighbors = I[0][1:]
                except:
                    neighbors = self._index.get_nns_by_vector(desc.vector, k + 1)[1:]
            else:
                try:
                    neighbors = self._index.get_nns_by_vector(desc.vector, k + 1)[1:]
                except:
                    neighbors = self._index.query(desc.vector, k + 1)[1:]
            
            for n_idx in neighbors:
                if isinstance(n_idx, np.ndarray):
                    n_idx = int(n_idx)
                if n_idx == i or n_idx >= len(self.descriptors):
                    continue
                neighbor = self.descriptors[n_idx]
                
                spatial_dist = desc.position.distance_to(neighbor.position)
                latent_dist = np.linalg.norm(desc.vector - neighbor.vector)
                
                spatial_distances.append(spatial_dist)
                latent_distances.append(latent_dist)
        
        if len(spatial_distances) == 0:
            return {
                "mean_spatial_distance": 0.0,
                "median_spatial_distance": 0.0,
                "mean_latent_distance": 0.0,
                "correlation": 0.0
            }
        
        return {
            "mean_spatial_distance": float(np.mean(spatial_distances)),
            "median_spatial_distance": float(np.median(spatial_distances)),
            "mean_latent_distance": float(np.mean(latent_distances)),
            "correlation": float(np.corrcoef(spatial_distances, latent_distances)[0, 1])
        }
    
    def save(self, path: str):
        """Сохранить карту."""
        data = {
            'descriptors': self.descriptors,
            'config': self.config,
            'latent_dim': self.latent_dim
        }
        
        with open(f"{path}_map.pkl", 'wb') as f:
            pickle.dump(data, f)
        
        if self._is_built and self.config.use_faiss:
            try:
                import faiss
                faiss.write_index(self._index, f"{path}_index.faiss")
            except:
                pass
        elif self._is_built:
            try:
                self._index.save(f"{path}_index.ann")
            except:
                pass
    
    @classmethod
    def load(cls, path: str):
        """Загрузить карту."""
        with open(f"{path}_map.pkl", 'rb') as f:
            data = pickle.load(f)
        
        instance = cls(data['latent_dim'], data['config'])
        instance.descriptors = data['descriptors']
        
        index_path_faiss = f"{path}_index.faiss"
        index_path_annoy = f"{path}_index.ann"
        
        if instance.config.use_faiss and os.path.exists(index_path_faiss):
            try:
                import faiss
                instance._index = faiss.read_index(index_path_faiss)
                instance._is_built = True
            except:
                pass
        elif os.path.exists(index_path_annoy):
            try:
                from annoy import AnnoyIndex
                instance._index = AnnoyIndex(instance.latent_dim, instance.config.metric)
                instance._index.load(index_path_annoy)
                instance._is_built = True
            except:
                pass
        
        return instance


class BruteForceIndex:
    """Brute force fallback when FAISS/Annoy not available."""
    
    def __init__(self, vectors: np.ndarray, metric: str = "euclidean"):
        self.vectors = vectors
        self.metric = metric
    
    def query(self, query_vector: np.ndarray, k: int):
        """Brute force search."""
        if self.metric == "euclidean":
            distances = np.linalg.norm(self.vectors - query_vector, axis=1)
        else:
            # Cosine similarity
            query_norm = query_vector / (np.linalg.norm(query_vector) + 1e-8)
            vec_norms = self.vectors / (np.linalg.norm(self.vectors, axis=1, keepdims=True) + 1e-8)
            similarities = np.dot(vec_norms, query_norm)
            distances = 1 - similarities
        
        indices = np.argsort(distances)[:k]
        return indices.tolist(), distances[indices].tolist()
