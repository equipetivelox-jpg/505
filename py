```python
import json
import random
from datetime import datetime, timedelta
from typing import List, Dict, Any
from collections import defaultdict
import statistics

class FinancialFailureScanner:
    """
    Scanner de falha financeira que analisa transações e identifica
    anomalias, fraudes potenciais e erros nos dados financeiros.
    """

    def __init__(self, threshold_std: float = 3.0, min_transaction_count: int = 10):
        """
        Inicializa o scanner de falha financeira.

        Args:
            threshold_std: Número de desvios padrão para detectar anomalias
            min_transaction_count: Mínimo de transações para análise estatística
        """
        self.threshold_std = threshold_std
        self.min_transaction_count = min_transaction_count
        self.transaction_data = []
        self.failure_reports = []

    def load_transactions(self, transactions: List[Dict[str, Any]]) -> None:
        """
        Carrega dados de transações para análise.

        Args:
            transactions: Lista de dicionários representando transações
        """
        self.transaction_data = transactions
        self.failure_reports = []

    def validate_transaction_structure(self) -> List[Dict[str, Any]]:
        """
        Valida a estrutura de cada transação.

        Returns:
            Lista de falhas de estrutura encontradas
        """
        failures = []
        required_fields = ['id', 'amount', 'timestamp', 'account_id', 'type']

        for i, tx in enumerate(self.transaction_data):
            for field in required_fields:
                if field not in tx:
                    failures.append({
                        'type': 'structure_error',
                        'severity': 'high',
                        'transaction_index': i,
                        'transaction_id': tx.get('id', 'unknown'),
                        'missing_field': field,
                        'message': f"Campo obrigatório '{field}' ausente"
                    })

        return failures

    def detect_outlier_transactions(self) -> List[Dict[str, Any]]:
        """
        Detecta transações com valores anômalos usando desvio padrão.

        Returns:
            Lista de transações outliers
        """
        if len(self.transaction_data) < self.min_transaction_count:
            return []

        amounts = [tx['amount'] for tx in self.transaction_data if 'amount' in tx]

        if not amounts:
            return []

        mean_amount = statistics.mean(amounts)
        std_amount = statistics.stdev(amounts) if len(amounts) > 1 else 0

        outliers = []
        for tx in self.transaction_data:
            if 'amount' not in tx:
                continue

            amount = tx['amount']
            z_score = (amount - mean_amount) / std_amount if std_amount > 0 else 0

            if abs(z_score) > self.threshold_std:
                outliers.append({
                    'type': 'outlier_transaction',
                    'severity': 'medium' if abs(z_score) < 5 else 'high',
                    'transaction_id': tx.get('id', 'unknown'),
                    'amount': amount,
                    'z_score': round(z_score, 2),
                    'mean': round(mean_amount, 2),
                    'std': round(std_amount, 2),
                    'message': f"Transação com valor anômalo (z-score: {z_score:.2f})"
                })

        return outliers

    def detect_duplicate_transactions(self) -> List[Dict[str, Any]]:
        """
        Detecta transações duplicadas.

        Returns:
            Lista de transações duplicadas
        """
        seen = {}
        duplicates = []

        for tx in self.transaction_data:
            key = (tx.get('amount'), tx.get('account_id'),
                  tx.get('timestamp'), tx.get('type'))

            if key in seen:
                duplicates.append({
                    'type': 'duplicate_transaction',
                    'severity': 'medium',
                    'transaction_id': tx.get('id', 'unknown'),
                    'duplicate_of': seen[key].get('id', 'unknown'),
                    'amount': tx.get('amount'),
                    'message': f"Transação duplicada detectada"
                })
            else:
                seen[key] = tx

        return duplicates

    def detect_negative_balance(self) -> List[Dict[str, Any]]:
        """
        Detecta transações que resultam em saldo negativo.

        Returns:
            Lista de transações com saldo negativo
        """
        failures = []
        balance = 0.0

        for tx in sorted(self.transaction_data,
                        key=lambda x: x.get('timestamp', '')):
            amount = tx.get('amount', 0)
            tx_type = tx.get('type', '').lower()

            if tx_type == 'credit' or tx_type == 'deposit':
                balance += amount
            elif tx_type == 'debit' or tx_type == 'withdrawal':
                balance -= amount

            if balance < 0:
                failures.append({
                    'type': 'negative_balance',
                    'severity': 'high',
                    'transaction_id': tx.get('id', 'unknown'),
                    'balance': round(balance, 2),
                    'amount': amount,
                    'message': f"Saldo negativo detectado ({balance:.2f})"
                })

        return failures

    def detect_temporal_anomalies(self) -> List[Dict[str, Any]]:
        """
        Detecta anomalias temporais (transações fora do padrão).

        Returns:
            Lista de anomalias temporais
        """
        failures = []
        if not self.transaction_data:
            return failures

        timestamps = []
        for tx in self.transaction_data:
            if 'timestamp' in tx:
                try:
                    ts = datetime.fromisoformat(tx['timestamp'].replace('Z', '+00:00'))
                    timestamps.append((tx, ts))
                except ValueError:
                    continue

        if len(timestamps) < 2:
            return failures

        timestamps.sort(key=lambda x: x[1])

        intervals = []
        for i in range(1, len(timestamps)):
            interval = (timestamps[i][1] - timestamps[i-1][1]).total_seconds()
            intervals.append(interval)

        if not intervals:
            return failures

        mean_interval = statistics.mean(intervals)
        std_interval = statistics.stdev(intervals) if len(intervals) > 1 else 0

        for i in range(1, len(timestamps)):
            interval = (timestamps[i][1] - timestamps[i-1][1]).total_seconds()
            if std_interval > 0:
                z_score = (interval - mean_interval) / std_interval
                if abs(z_score) > self.threshold_std:
                    tx = timestamps[i][0]
                    failures.append({
                        'type': 'temporal_anomaly',
                        'severity': 'medium',
                        'transaction_id': tx.get('id', 'unknown'),
                        'interval_seconds': interval,
                        'z_score': round(z_score, 2),
                        'message': f"Intervalo anômalo entre transações ({interval:.0f}s)"
                    })

        return failures

    def detect_round_number_suspicion(self) -> List[Dict[str, Any]]:
        """
        Detecta transações com valores redondos suspeitos (potencial fraude).

        Returns:
            Lista de transações com valores redondos
        """
        failures = []
        suspicious_patterns = [100, 500, 1000, 5000, 10000, 50000, 100000]

        for tx in self.transaction_data:
            amount = tx.get('amount', 0)
            if amount in suspicious_patterns:
                failures.append({
                    'type': 'round_number_suspicion',
                    'severity': 'low',
                    'transaction_id': tx.get('id', 'unknown'),
                    'amount': amount,
                    'message': f"Valor redondo suspeito ({amount})"
                })

        return failures

    def detect_velocity_anomalies(self) -> List[Dict[str, Any]]:
        """
        Detecta anomalias de velocidade (muitas transações em pouco tempo).

        Returns:
            Lista de anomalias de velocidade
        """
        failures = []
        account_transactions = defaultdict(list)

        for tx in self.transaction_data:
            if 'account_id' in tx and 'timestamp' in tx:
                try:
                    ts = datetime.fromisoformat(tx['timestamp'].replace('Z', '+00:00'))
                    account_transactions[tx['account_id']].append((ts, tx))
                except ValueError:
                    continue

        for account_id, txs in account_transactions.items():
            if len(txs) < 3:
                continue

            txs.sort(key=lambda x: x[0])

            # Verifica janelas de 1 minuto
            for i in range(len(txs) - 1):
                count = 0
                for j in range(i, min(i + 10, len(txs))):
                    if (txs[j][0] - txs[i][0]).total_seconds() <= 60:
                        count += 1
                    else:
                        break

                if count >= 3:
                    failures.append({
                        'type': 'velocity_anomaly',
                        'severity': 'high',
                        'account_id': account_id,
                        'transaction_count': count,
                        'window_seconds': 60,
                        'message': f"{count} transações em 60 segundos na conta {account_id}"
                    })
                    break

        return failures

    def run_full_scan(self) -> Dict[str, Any]:
        """
        Executa o scan completo de falhas financeiras.

        Returns:
            Dicionário com relatório completo de falhas
        """
        if not self.transaction_data:
            return {
                'error': 'Nenhuma transação carregada para análise',
                'total_transactions': 0,
                'failures': []
            }

        # Executa todas as verificações
        all_failures = []

        # 1. Validação de estrutura
        structure_failures = self.validate_transaction_structure()
        all_failures.extend(structure_failures)

        # 2. Detecção de outliers
        outlier_failures = self.detect_outlier_transactions()
        all_failures.extend(outlier_failures)

        # 3. Detecção de duplicatas
        duplicate_failures = self.detect_duplicate_transactions()
        all_failures.extend(duplicate_failures)

       
