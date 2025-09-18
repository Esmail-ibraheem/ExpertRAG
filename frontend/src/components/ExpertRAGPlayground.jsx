import React, { useState, useEffect } from 'react';
import axios from 'axios';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from './ui/card';
import { Button } from './ui/button';
import { Input } from './ui/input';
import { Badge } from './ui/badge';
import { Tabs, TabsContent, TabsList, TabsTrigger } from './ui/tabs';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from './ui/select';
import { Progress } from './ui/progress';
import { Separator } from './ui/separator';
import { ScrollArea } from './ui/scroll-area';
import { Alert, AlertDescription, AlertTitle } from './ui/alert';
import { Loader2, Brain, Search, Zap, FileText, BarChart3, Settings, Sparkles } from 'lucide-react';

const BACKEND_URL = process.env.REACT_APP_BACKEND_URL;
const API = `${BACKEND_URL}/api`;

const ExpertRAGPlayground = () => {
  const [query, setQuery] = useState('');
  const [loading, setLoading] = useState(false);
  const [response, setResponse] = useState(null);
  const [error, setError] = useState(null);
  const [stats, setStats] = useState(null);
  const [demoQueries, setDemoQueries] = useState([]);
  
  // Configuration
  const [retrievalMode, setRetrievalMode] = useState('auto');
  const [fusionMode, setFusionMode] = useState('concat');
  const [topK, setTopK] = useState(5);
  const [maxSteps, setMaxSteps] = useState(2);

  useEffect(() => {
    fetchStats();
    fetchDemoQueries();
  }, []);

  const fetchStats = async () => {
    try {
      const res = await axios.get(`${API}/expertrag/stats`);
      setStats(res.data);
    } catch (err) {
      console.error('Failed to fetch stats:', err);
    }
  };

  const fetchDemoQueries = async () => {
    try {
      const res = await axios.get(`${API}/expertrag/demo-queries`);
      setDemoQueries(res.data.demo_queries);
    } catch (err) {
      console.error('Failed to fetch demo queries:', err);
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!query.trim()) return;

    setLoading(true);
    setError(null);
    setResponse(null);

    try {
      const res = await axios.post(`${API}/expertrag/generate`, {
        query: query.trim(),
        retrieval: retrievalMode,
        top_k: topK,
        fusion: fusionMode,
        max_steps: maxSteps
      });

      setResponse(res.data);
    } catch (err) {
      setError(err.response?.data?.detail || 'Failed to generate response');
    } finally {
      setLoading(false);
    }
  };

  const loadDemoQuery = (demoQuery) => {
    setQuery(demoQuery.query);
  };

  const getRetrievalModeColor = (mode) => {
    switch (mode) {
      case 'auto': return 'bg-blue-500';
      case 'on': return 'bg-green-500';
      case 'off': return 'bg-gray-500';
      default: return 'bg-blue-500';
    }
  };

  const getConfidenceColor = (confidence) => {
    if (confidence >= 0.8) return 'text-green-600';
    if (confidence >= 0.6) return 'text-yellow-600';
    return 'text-red-600';
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-50 to-indigo-50 p-4">
      <div className="max-w-7xl mx-auto">
        {/* Header */}
        <div className="text-center mb-8">
          <div className="flex items-center justify-center gap-3 mb-4">
            <div className="p-3 bg-gradient-to-r from-purple-600 to-indigo-600 rounded-xl">
              <Brain className="w-8 h-8 text-white" />
            </div>
            <h1 className="text-4xl font-bold bg-gradient-to-r from-purple-600 to-indigo-600 bg-clip-text text-transparent">
              ExpertRAG
            </h1>
          </div>
          <p className="text-lg text-slate-600 max-w-2xl mx-auto">
            Dynamic Retrieval-Augmented Generation with Mixture of Experts
          </p>
          <p className="text-sm text-slate-500 mt-2">
            Intelligent gating decides when to retrieve vs use parametric knowledge
          </p>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-4 gap-6">
          {/* Main Query Interface */}
          <div className="lg:col-span-3 space-y-6">
            {/* Query Input */}
            <Card className="shadow-lg border-0 bg-white/70 backdrop-blur-sm">
              <CardHeader>
                <div className="flex items-center gap-2">
                  <Sparkles className="w-5 h-5 text-purple-600" />
                  <CardTitle>Ask ExpertRAG</CardTitle>
                </div>
              </CardHeader>
              <CardContent>
                <form onSubmit={handleSubmit} className="space-y-4">
                  <div className="flex gap-3">
                    <Input
                      value={query}
                      onChange={(e) => setQuery(e.target.value)}
                      placeholder="Ask me anything... (e.g., What is artificial intelligence?)"
                      className="flex-1 h-12 text-lg border-2 focus:border-purple-400"
                      disabled={loading}
                    />
                    <Button
                      type="submit"
                      disabled={loading || !query.trim()}
                      className="h-12 px-8 bg-gradient-to-r from-purple-600 to-indigo-600 hover:from-purple-700 hover:to-indigo-700"
                    >
                      {loading ? (
                        <Loader2 className="w-5 h-5 animate-spin" />
                      ) : (
                        <Search className="w-5 h-5" />
                      )}
                    </Button>
                  </div>

                  {/* Configuration Panel */}
                  <div className="grid grid-cols-2 md:grid-cols-4 gap-4 p-4 bg-slate-50 rounded-lg">
                    <div>
                      <label className="text-sm font-medium text-slate-700 mb-1 block">
                        Retrieval Mode
                      </label>
                      <Select value={retrievalMode} onValueChange={setRetrievalMode}>
                        <SelectTrigger className="h-9">
                          <SelectValue />
                        </SelectTrigger>
                        <SelectContent>
                          <SelectItem value="auto">Auto (Gated)</SelectItem>
                          <SelectItem value="on">Always Retrieve</SelectItem>
                          <SelectItem value="off">Parametric Only</SelectItem>
                        </SelectContent>
                      </Select>
                    </div>

                    <div>
                      <label className="text-sm font-medium text-slate-700 mb-1 block">
                        Fusion Mode
                      </label>
                      <Select value={fusionMode} onValueChange={setFusionMode}>
                        <SelectTrigger className="h-9">
                          <SelectValue />
                        </SelectTrigger>
                        <SelectContent>
                          <SelectItem value="concat">Concatenation</SelectItem>
                          <SelectItem value="augment">Augmentation</SelectItem>
                        </SelectContent>
                      </Select>
                    </div>

                    <div>
                      <label className="text-sm font-medium text-slate-700 mb-1 block">
                        Top-K Docs
                      </label>
                      <Select value={topK.toString()} onValueChange={(v) => setTopK(parseInt(v))}>
                        <SelectTrigger className="h-9">
                          <SelectValue />
                        </SelectTrigger>
                        <SelectContent>
                          <SelectItem value="3">3</SelectItem>
                          <SelectItem value="5">5</SelectItem>
                          <SelectItem value="10">10</SelectItem>
                        </SelectContent>
                      </Select>
                    </div>

                    <div>
                      <label className="text-sm font-medium text-slate-700 mb-1 block">
                        Max Steps
                      </label>
                      <Select value={maxSteps.toString()} onValueChange={(v) => setMaxSteps(parseInt(v))}>
                        <SelectTrigger className="h-9">
                          <SelectValue />
                        </SelectTrigger>
                        <SelectContent>
                          <SelectItem value="1">1</SelectItem>
                          <SelectItem value="2">2</SelectItem>
                        </SelectContent>
                      </Select>
                    </div>
                  </div>
                </form>
              </CardContent>
            </Card>

            {/* Error Display */}
            {error && (
              <Alert className="border-red-200 bg-red-50">
                <AlertTitle className="text-red-800">Error</AlertTitle>
                <AlertDescription className="text-red-700">{error}</AlertDescription>
              </Alert>
            )}

            {/* Response Display */}
            {response && (
              <Card className="shadow-lg border-0 bg-white/70 backdrop-blur-sm">
                <CardHeader>
                  <div className="flex items-center justify-between">
                    <CardTitle className="flex items-center gap-2">
                      <Zap className="w-5 h-5 text-yellow-500" />
                      Generated Response
                    </CardTitle>
                    <div className="flex items-center gap-2">
                      <Badge
                        className={`${getRetrievalModeColor(retrievalMode)} text-white`}
                      >
                        {retrievalMode.toUpperCase()}
                      </Badge>
                      {response.used_retrieval && (
                        <Badge variant="outline" className="border-green-500 text-green-700">
                          Retrieved
                        </Badge>
                      )}
                    </div>
                  </div>
                </CardHeader>
                <CardContent className="space-y-6">
                  {/* Gating Probability */}
                  <div className="space-y-2">
                    <div className="flex items-center justify-between">
                      <span className="text-sm font-medium text-slate-700">
                        Retrieval Probability
                      </span>
                      <span className="text-sm font-mono text-slate-600">
                        {(response.retrieval_probability * 100).toFixed(1)}%
                      </span>
                    </div>
                    <Progress
                      value={response.retrieval_probability * 100}
                      className="h-3"
                    />
                    <div className="text-xs text-slate-500">
                      {response.retrieval_probability >= 0.5
                        ? "Above threshold - retrieval triggered"
                        : "Below threshold - parametric response"}
                    </div>
                  </div>

                  {/* Answer */}
                  <div className="space-y-2">
                    <h4 className="font-semibold text-slate-800">Answer</h4>
                    <div className="p-4 bg-slate-50 rounded-lg border-l-4 border-purple-500">
                      <p className="text-slate-800 leading-relaxed">{response.answer}</p>
                    </div>
                  </div>

                  {/* Metrics */}
                  <div className="grid grid-cols-2 md:grid-cols-4 gap-4 p-4 bg-slate-50 rounded-lg">
                    <div className="text-center">
                      <div className={`text-lg font-bold ${getConfidenceColor(response.confidence)}`}>
                        {(response.confidence * 100).toFixed(1)}%
                      </div>
                      <div className="text-xs text-slate-500">Confidence</div>
                    </div>
                    <div className="text-center">
                      <div className="text-lg font-bold text-slate-700">{response.tokens}</div>
                      <div className="text-xs text-slate-500">Tokens</div>
                    </div>
                    <div className="text-center">
                      <div className="text-lg font-bold text-slate-700">
                        {Math.round(response.latency_ms)}ms
                      </div>
                      <div className="text-xs text-slate-500">Latency</div>
                    </div>
                    <div className="text-center">
                      <div className="text-lg font-bold text-slate-700">{response.citations.length}</div>
                      <div className="text-xs text-slate-500">Citations</div>
                    </div>
                  </div>

                  {/* Citations */}
                  {response.citations.length > 0 && (
                    <div className="space-y-3">
                      <h4 className="font-semibold text-slate-800 flex items-center gap-2">
                        <FileText className="w-4 h-4" />
                        Retrieved Sources
                      </h4>
                      <div className="space-y-2">
                        {response.citations.map((citation, idx) => (
                          <div key={idx} className="p-3 bg-blue-50 rounded-lg border-l-4 border-blue-400">
                            <div className="flex items-center justify-between mb-2">
                              <h5 className="font-medium text-blue-900">{citation.title}</h5>
                              <Badge variant="outline" className="text-xs">
                                {citation.score.toFixed(3)}
                              </Badge>
                            </div>
                            <p className="text-sm text-blue-800">{citation.snippet}</p>
                            {citation.url && (
                              <a
                                href={citation.url}
                                target="_blank"
                                rel="noopener noreferrer"
                                className="text-xs text-blue-600 hover:underline mt-1 inline-block"
                              >
                                {citation.url}
                              </a>
                            )}
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* Retrieval Steps */}
                  {response.steps.length > 0 && (
                    <div className="space-y-3">
                      <h4 className="font-semibold text-slate-800">Retrieval Steps</h4>
                      {response.steps.map((step, idx) => (
                        <div key={idx} className="p-3 bg-green-50 rounded-lg border-l-4 border-green-400">
                          <div className="flex items-center justify-between mb-2">
                            <span className="font-medium text-green-900">Step {step.step_num}</span>
                            <span className="text-xs text-green-700">
                              {Math.round(step.latency_ms)}ms
                            </span>
                          </div>
                          <p className="text-sm text-green-800 mb-2">
                            <strong>Query:</strong> {step.subquery}
                          </p>
                          <p className="text-xs text-green-700">
                            Retrieved {step.docs.length} documents
                          </p>
                        </div>
                      ))}
                    </div>
                  )}
                </CardContent>
              </Card>
            )}
          </div>

          {/* Sidebar */}
          <div className="space-y-6">
            {/* System Stats */}
            <Card className="shadow-lg border-0 bg-white/70 backdrop-blur-sm">
              <CardHeader>
                <CardTitle className="flex items-center gap-2 text-lg">
                  <BarChart3 className="w-5 h-5" />
                  System Stats
                </CardTitle>
              </CardHeader>
              <CardContent className="space-y-3">
                {stats ? (
                  <>
                    <div className="flex justify-between">
                      <span className="text-sm text-slate-600">Documents</span>
                      <span className="text-sm font-mono font-semibold">
                        {stats.retriever.total_documents}
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-sm text-slate-600">Embedding Model</span>
                      <span className="text-xs font-mono text-slate-500">
                        {stats.retriever.model_name}
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-sm text-slate-600">Gate Threshold</span>
                      <span className="text-sm font-mono font-semibold">
                        {stats.gating_threshold}
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-sm text-slate-600">Fusion Mode</span>
                      <span className="text-sm font-mono">
                        {stats.system_config.default_fusion_mode}
                      </span>
                    </div>
                  </>
                ) : (
                  <div className="text-center text-slate-500">
                    <Loader2 className="w-4 h-4 animate-spin mx-auto mb-2" />
                    Loading stats...
                  </div>
                )}
              </CardContent>
            </Card>

            {/* Demo Queries */}
            <Card className="shadow-lg border-0 bg-white/70 backdrop-blur-sm">
              <CardHeader>
                <CardTitle className="flex items-center gap-2 text-lg">
                  <Settings className="w-5 h-5" />
                  Demo Queries
                </CardTitle>
                <CardDescription>
                  Try these examples to see the gating in action
                </CardDescription>
              </CardHeader>
              <CardContent>
                <ScrollArea className="h-64">
                  <div className="space-y-2">
                    {demoQueries.map((demo, idx) => (
                      <div key={idx} className="p-3 bg-slate-50 rounded-lg hover:bg-slate-100 transition-colors">
                        <Button
                          variant="ghost"
                          className="w-full text-left p-0 h-auto justify-start"
                          onClick={() => loadDemoQuery(demo)}
                        >
                          <div className="w-full">
                            <p className="text-sm font-medium text-slate-800 mb-1">
                              {demo.query}
                            </p>
                            <div className="flex items-center gap-2">
                              <Badge
                                variant={demo.expected_retrieval ? "default" : "secondary"}
                                className="text-xs"
                              >
                                {demo.expected_retrieval ? "Retrieval Expected" : "Parametric Expected"}
                              </Badge>
                            </div>
                          </div>
                        </Button>
                      </div>
                    ))}
                  </div>
                </ScrollArea>
              </CardContent>
            </Card>
          </div>
        </div>
      </div>
    </div>
  );
};

export default ExpertRAGPlayground;