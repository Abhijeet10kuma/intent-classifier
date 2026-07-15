from collections import Counter, defaultdict
import numpy as np

def cluster_semantic_errors(sentences: list) -> list:
    """
    Groups a list of misclassified sentences by semantic similarity.
    Extracts embeddings using DistilBERT CLS tokens and clusters them via KMeans.
    """
    if not sentences:
        return []
        
    try:
        import torch
        from transformers import AutoTokenizer, AutoModel
        from sklearn.cluster import KMeans
        
        # 1. Load tokenizer and model (uses cached local copy of distilbert-base-uncased)
        base_model_name = "distilbert-base-uncased"
        tokenizer = AutoTokenizer.from_pretrained(base_model_name)
        model = AutoModel.from_pretrained(base_model_name)
        model.eval()
        
        # 2. Extract [CLS] token representations
        inputs = tokenizer(sentences, padding=True, truncation=True, return_tensors="pt", max_length=512)
        with torch.no_grad():
            outputs = model(**inputs)
            embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
            
        # 3. Fit KMeans clustering
        n_clusters = min(5, len(sentences))
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(embeddings)
        
        # 4. Build clusters list
        clusters = []
        for i in range(n_clusters):
            cluster_sents = [sentences[idx] for idx, lbl in enumerate(labels) if lbl == i]
            
            # Simple keyword extraction: find most frequent non-stop words
            words = []
            stopwords = {"i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours", 
                         "he", "him", "his", "she", "her", "it", "its", "they", "them", "their", "what", "which", 
                         "who", "whom", "this", "that", "am", "is", "are", "was", "were", "be", "been", "being", 
                         "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an", "the", "and", 
                         "but", "if", "or", "because", "as", "until", "while", "of", "at", "by", "for", "with", 
                         "about", "against", "between", "into", "through", "during", "before", "after", "above", 
                         "below", "to", "from", "up", "down", "in", "out", "on", "off", "over", "under", "again", 
                         "further", "then", "once", "here", "there", "when", "where", "why", "how", "all", "any", 
                         "both", "each", "few", "more", "most", "other", "some", "such", "no", "nor", "not", "only", 
                         "own", "same", "so", "than", "too", "very", "can", "will", "just", "should", "now"}
            
            for s in cluster_sents:
                words.extend([w.lower().strip("?!.,") for w in s.split() if w.lower().strip("?!.,") not in stopwords])
                
            common_words = [item[0] for item in Counter(words).most_common(5)]
            
            clusters.append({
                "cluster_id": i,
                "representative_words": common_words,
                "sentences": cluster_sents
            })
            
        return clusters
    except Exception as e:
        from loguru import logger
        logger.warning(f"Failed to cluster semantic errors: {e}")
        return []

def compute_error_analysis(sentences, true_labels, predicted_labels, confidences) -> dict:
    """
    Analyzes misclassified samples to compute worst-performing intents,
    confusing pairs, FPR/FNR per intent, confidence summaries, and error groupings.
    Also clusters misclassified samples by semantic similarity (stretch goal).
    """
    misclassified_samples = []
    correct_confidences = []
    incorrect_confidences = []
    
    # Track counts per intent to compute rates
    intent_stats = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "conf_sum": 0.0, "total": 0})
    all_intents = sorted(list(set(true_labels) | set(predicted_labels)))
    
    for sent, true, pred, conf in zip(sentences, true_labels, predicted_labels, confidences):
        is_correct = (true == pred)
        
        # Track confidence lists
        if is_correct:
            correct_confidences.append(conf)
        else:
            incorrect_confidences.append(conf)
            misclassified_samples.append({
                "sentence": sent,
                "true_label": true,
                "predicted_label": pred,
                "confidence": float(conf)
            })
            
        # Update confusion stats per intent
        for intent in all_intents:
            if true == intent and pred == intent:
                intent_stats[intent]["tp"] += 1
            elif true != intent and pred == intent:
                intent_stats[intent]["fp"] += 1
            elif true == intent and pred != intent:
                intent_stats[intent]["fn"] += 1
            else:
                intent_stats[intent]["tn"] += 1
                
        intent_stats[true]["total"] += 1
        intent_stats[true]["conf_sum"] += conf

    # 1. Group misclassified by confidence bucket
    conf_buckets = {
        "0.0-0.2": 0,
        "0.2-0.4": 0,
        "0.4-0.6": 0,
        "0.6-0.8": 0,
        "0.8-1.0": 0
    }
    
    for sample in misclassified_samples:
        c = sample["confidence"]
        if c < 0.2:
            bucket = "0.0-0.2"
        elif c < 0.4:
            bucket = "0.2-0.4"
        elif c < 0.6:
            bucket = "0.4-0.6"
        elif c < 0.8:
            bucket = "0.6-0.8"
        else:
            bucket = "0.8-1.0"
        conf_buckets[bucket] += 1

    # 2. Confusing pairs (true vs predicted co-occurrence)
    confusing_pairs_counter = Counter()
    for sample in misclassified_samples:
        confusing_pairs_counter[(sample["true_label"], sample["predicted_label"])] += 1
        
    top_confusing_pairs = [
        {"true_label": pair[0], "predicted_label": pair[1], "count": count}
        for pair, count in confusing_pairs_counter.most_common(10)
    ]

    # 3. FPR/FNR and metrics per intent
    intent_metrics = {}
    for intent in all_intents:
        stats = intent_stats[intent]
        tp, fp, fn, tn = stats["tp"], stats["fp"], stats["fn"], stats["tn"]
        
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
        accuracy = tp / stats["total"] if stats["total"] > 0 else 0.0
        avg_confidence = stats["conf_sum"] / stats["total"] if stats["total"] > 0 else 0.0
        
        intent_metrics[intent] = {
            "fpr": float(fpr),
            "fnr": float(fnr),
            "accuracy": float(accuracy),
            "avg_confidence": float(avg_confidence)
        }
        
    # Worst-performing intents based on accuracy
    worst_performing_intents = sorted(
        [{"intent": k, "accuracy": v["accuracy"]} for k, v in intent_metrics.items()],
        key=lambda x: x["accuracy"]
    )[:10]

    # Average confidence summary
    avg_correct_conf = float(np.mean(correct_confidences)) if correct_confidences else 0.0
    avg_incorrect_conf = float(np.mean(incorrect_confidences)) if incorrect_confidences else 0.0

    # 4. Semantic similarity error clustering (stretch goal)
    error_sentences = [sample["sentence"] for sample in misclassified_samples]
    semantic_clusters = cluster_semantic_errors(error_sentences)

    return {
        "misclassified_samples": misclassified_samples[:100],  # Cap sample list size
        "total_misclassified": len(misclassified_samples),
        "confidence_buckets": conf_buckets,
        "top_confusing_pairs": top_confusing_pairs,
        "worst_performing_intents": worst_performing_intents,
        "intent_metrics": intent_metrics,
        "avg_confidence_correct": round(avg_correct_conf, 4),
        "avg_confidence_incorrect": round(avg_incorrect_conf, 4),
        "semantic_error_clusters": semantic_clusters
    }
