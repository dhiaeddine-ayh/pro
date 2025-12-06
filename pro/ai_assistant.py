"""
AI Assistant module for the ML Classification System.
Provides natural language interaction for data understanding and model explanation.
Supports OpenAI, Anthropic, and Google AI (Gemini) APIs.
"""

import json
from typing import Dict, Any, Optional, List
import pandas as pd


class AIAssistant:
    """
    AI Assistant that uses external LLM APIs to answer questions
    about data and classification results.
    """
    
    SUPPORTED_PROVIDERS = ['openai', 'anthropic', 'google']
    
    def __init__(self, provider: str, api_key: str, model: Optional[str] = None):
        """
        Initialize the AI Assistant.
        
        Args:
            provider: API provider ('openai', 'anthropic', or 'google')
            api_key: API key for the provider
            model: Optional model name override
        """
        self.provider = provider.lower()
        self.api_key = api_key
        self.model = model
        
        # Default models
        if self.model is None:
            if self.provider == 'openai':
                self.model = 'gpt-4o-mini'
            elif self.provider == 'anthropic':
                self.model = 'claude-3-haiku-20240307'
            elif self.provider == 'google':
                self.model = 'gemini-1.5-flash'
        
        # Context storage
        self.data_context: Optional[Dict[str, Any]] = None
        self.model_context: Optional[Dict[str, Any]] = None
        self.metrics_context: Optional[Dict[str, Any]] = None
        self.conversation_history: List[Dict[str, str]] = []
        
        # Initialize clients
        self._init_client()
    
    def _init_client(self):
        """Initialize the API client based on provider."""
        if self.provider == 'openai':
            try:
                from openai import OpenAI
                self.client = OpenAI(api_key=self.api_key)
            except ImportError:
                raise ImportError("OpenAI package not installed. Run: pip install openai")
        elif self.provider == 'anthropic':
            try:
                import anthropic
                self.client = anthropic.Anthropic(api_key=self.api_key)
            except ImportError:
                raise ImportError("Anthropic package not installed. Run: pip install anthropic")
        elif self.provider == 'google':
            try:
                import google.generativeai as genai
                genai.configure(api_key=self.api_key)
                self.client = genai.GenerativeModel(self.model)
            except ImportError:
                raise ImportError("Google AI package not installed. Run: pip install google-generativeai")
        else:
            raise ValueError(f"Unsupported provider: {self.provider}. Supported: {self.SUPPORTED_PROVIDERS}")
    
    def set_data_context(self, df: pd.DataFrame, sample_rows: int = 5):
        """
        Set the data context for the assistant.
        
        Args:
            df: The DataFrame being analyzed
            sample_rows: Number of sample rows to include
        """
        self.data_context = {
            'columns': list(df.columns),
            'dtypes': {col: str(df[col].dtype) for col in df.columns},
            'shape': {'rows': len(df), 'columns': len(df.columns)},
            'sample_data': df.head(sample_rows).to_dict('records'),
            'statistics': {
                col: {
                    'missing': int(df[col].isnull().sum()),
                    'unique': int(df[col].nunique())
                }
                for col in df.columns
            },
            'numeric_stats': df.describe().to_dict() if not df.select_dtypes(include=['number']).empty else {}
        }
    
    def set_model_context(
        self,
        model_type: str,
        feature_columns: List[str],
        target_column: str,
        feature_importance: Optional[Dict[str, float]] = None,
        class_labels: Optional[List[str]] = None
    ):
        """
        Set the model context for the assistant.
        
        Args:
            model_type: Type of model being used
            feature_columns: List of feature column names
            target_column: Target column name
            feature_importance: Optional dictionary of feature importances
            class_labels: Optional list of class labels
        """
        self.model_context = {
            'model_type': model_type,
            'feature_columns': feature_columns,
            'target_column': target_column,
            'feature_importance': feature_importance,
            'class_labels': class_labels
        }
    
    def set_metrics_context(self, metrics: Dict[str, Any]):
        """
        Set the evaluation metrics context.
        
        Args:
            metrics: Dictionary of evaluation metrics
        """
        self.metrics_context = {
            'accuracy': metrics.get('accuracy'),
            'precision': metrics.get('precision_weighted'),
            'recall': metrics.get('recall_weighted'),
            'f1': metrics.get('f1_weighted'),
            'confusion_matrix': metrics.get('confusion_matrix'),
            'classification_report': metrics.get('classification_report')
        }
    
    def _build_system_prompt(self) -> str:
        """Build the system prompt with current context."""
        prompt_parts = [
            "You are an AI assistant specialized in helping users understand their data and machine learning classification results.",
            "You provide clear, concise explanations in natural language.",
            "When explaining technical concepts, use simple terms that non-experts can understand.",
            ""
        ]
        
        if self.data_context:
            prompt_parts.append("## Dataset Information")
            prompt_parts.append(f"- Total rows: {self.data_context['shape']['rows']}")
            prompt_parts.append(f"- Total columns: {self.data_context['shape']['columns']}")
            prompt_parts.append(f"- Columns: {', '.join(self.data_context['columns'])}")
            prompt_parts.append(f"- Column types: {json.dumps(self.data_context['dtypes'], indent=2)}")
            prompt_parts.append(f"- Sample data (first rows): {json.dumps(self.data_context['sample_data'], indent=2)}")
            if self.data_context.get('numeric_stats'):
                prompt_parts.append(f"- Numeric statistics: {json.dumps(self.data_context['numeric_stats'], indent=2)}")
            prompt_parts.append("")
        
        if self.model_context:
            prompt_parts.append("## Model Information")
            prompt_parts.append(f"- Model type: {self.model_context['model_type']}")
            prompt_parts.append(f"- Target column: {self.model_context['target_column']}")
            prompt_parts.append(f"- Feature columns: {', '.join(self.model_context['feature_columns'])}")
            if self.model_context.get('class_labels'):
                prompt_parts.append(f"- Class labels: {', '.join(map(str, self.model_context['class_labels']))}")
            if self.model_context.get('feature_importance'):
                top_features = dict(list(self.model_context['feature_importance'].items())[:10])
                prompt_parts.append(f"- Top feature importances: {json.dumps(top_features, indent=2)}")
            prompt_parts.append("")
        
        if self.metrics_context:
            prompt_parts.append("## Model Evaluation Metrics")
            prompt_parts.append(f"- Accuracy: {self.metrics_context.get('accuracy', 'N/A'):.4f}" if self.metrics_context.get('accuracy') else "- Accuracy: N/A")
            prompt_parts.append(f"- Precision (weighted): {self.metrics_context.get('precision', 'N/A'):.4f}" if self.metrics_context.get('precision') else "- Precision: N/A")
            prompt_parts.append(f"- Recall (weighted): {self.metrics_context.get('recall', 'N/A'):.4f}" if self.metrics_context.get('recall') else "- Recall: N/A")
            prompt_parts.append(f"- F1 Score (weighted): {self.metrics_context.get('f1', 'N/A'):.4f}" if self.metrics_context.get('f1') else "- F1 Score: N/A")
            if self.metrics_context.get('confusion_matrix'):
                prompt_parts.append(f"- Confusion Matrix: {json.dumps(self.metrics_context['confusion_matrix'])}")
            prompt_parts.append("")
        
        return "\n".join(prompt_parts)
    
    def _call_openai(self, messages: List[Dict[str, str]]) -> str:
        """Make a call to OpenAI API."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.7,
            max_tokens=1000
        )
        return response.choices[0].message.content
    
    def _call_anthropic(self, system_prompt: str, messages: List[Dict[str, str]]) -> str:
        """Make a call to Anthropic API."""
        response = self.client.messages.create(
            model=self.model,
            max_tokens=1000,
            system=system_prompt,
            messages=messages
        )
        return response.content[0].text
    
    def _call_google(self, system_prompt: str, messages: List[Dict[str, str]]) -> str:
        """Make a call to Google AI (Gemini) API."""
        # Build conversation for Gemini
        chat = self.client.start_chat(history=[])
        
        # Combine system prompt with user message
        full_prompt = f"{system_prompt}\n\nUser: {messages[-1]['content']}"
        
        response = chat.send_message(full_prompt)
        return response.text
    
    def chat(self, message: str) -> str:
        """
        Send a message and get a response.
        
        Args:
            message: User's message/question
            
        Returns:
            AI assistant's response
        """
        system_prompt = self._build_system_prompt()
        
        # Add to conversation history
        self.conversation_history.append({"role": "user", "content": message})
        
        try:
            if self.provider == 'openai':
                messages = [{"role": "system", "content": system_prompt}]
                # Include recent conversation history (last 10 exchanges)
                messages.extend(self.conversation_history[-20:])
                response = self._call_openai(messages)
            
            elif self.provider == 'anthropic':
                # Format messages for Anthropic
                messages = []
                for msg in self.conversation_history[-20:]:
                    messages.append({
                        "role": msg["role"],
                        "content": msg["content"]
                    })
                response = self._call_anthropic(system_prompt, messages)
            
            elif self.provider == 'google':
                # Format messages for Google AI
                messages = self.conversation_history[-20:]
                response = self._call_google(system_prompt, messages)
            
            else:
                response = f"Error: Unsupported provider {self.provider}"
            
            # Add response to history
            self.conversation_history.append({"role": "assistant", "content": response})
            
            return response
            
        except Exception as e:
            error_msg = f"Error calling {self.provider} API: {str(e)}"
            return error_msg
    
    def explain_dataset(self) -> str:
        """Generate an explanation of the current dataset."""
        if not self.data_context:
            return "No dataset context has been set. Please upload and configure your data first."
        
        prompt = """Please provide a comprehensive but concise explanation of this dataset:
1. What does the dataset appear to describe?
2. What are the key columns and what do they represent?
3. What are some notable statistics or patterns?
4. Are there any data quality issues (missing values, etc.)?

Keep the explanation clear and accessible to non-technical users."""
        
        return self.chat(prompt)
    
    def explain_model_results(self) -> str:
        """Explain the current model's evaluation results."""
        if not self.metrics_context:
            return "No model metrics have been set. Please train and evaluate a model first."
        
        prompt = """Based on the model evaluation metrics provided, please explain:
1. How well is the model performing overall?
2. What does the accuracy score tell us?
3. Are there signs of overfitting or underfitting?
4. Which classes (if any) are harder to predict correctly?
5. What improvements might be considered?

Explain in terms that a non-expert can understand."""
        
        return self.chat(prompt)
    
    def explain_prediction(
        self,
        input_data: Dict[str, Any],
        prediction: str,
        probabilities: Optional[Dict[str, float]] = None
    ) -> str:
        """
        Explain a single prediction.
        
        Args:
            input_data: The input features used for prediction
            prediction: The predicted class
            probabilities: Optional class probabilities
            
        Returns:
            Natural language explanation of the prediction
        """
        prompt = f"""A prediction was made with the following details:

Input data: {json.dumps(input_data, indent=2)}

Predicted class: {prediction}
"""
        
        if probabilities:
            prompt += f"\nClass probabilities: {json.dumps(probabilities, indent=2)}"
        
        if self.model_context and self.model_context.get('feature_importance'):
            top_features = dict(list(self.model_context['feature_importance'].items())[:5])
            prompt += f"\n\nTop important features for this model: {json.dumps(top_features, indent=2)}"
        
        prompt += """

Please explain:
1. Why the model likely made this prediction
2. Which features appear most influential for this prediction
3. How confident the model seems (based on probabilities if available)
4. Any caveats or considerations about this prediction"""
        
        return self.chat(prompt)
    
    def clear_conversation(self):
        """Clear the conversation history."""
        self.conversation_history = []


def test_api_connection(provider: str, api_key: str, model: Optional[str] = None) -> Dict[str, Any]:
    """
    Test if the API connection works.
    
    Args:
        provider: API provider name
        api_key: API key to test
        model: Optional model name (for Google AI)
        
    Returns:
        Dictionary with 'success' boolean and 'message' string
    """
    try:
        assistant = AIAssistant(provider, api_key, model=model)
        response = assistant.chat("Hello, respond with just 'Connection successful'")
        if response and 'Error' not in response:
            return {'success': True, 'message': 'API connection successful!'}
        else:
            return {'success': False, 'message': response}
    except Exception as e:
        return {'success': False, 'message': f'Connection failed: {str(e)}'}
