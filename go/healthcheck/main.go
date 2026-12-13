// Enterprise Document Intelligence — Go Health Monitor Daemon
//
// Periodically polls the FastAPI backend health endpoint and logs structured
// metrics. Exits non-zero if the backend is unhealthy for too many consecutive checks.
//
// Usage:
//   go run main.go --url http://localhost:8000 --interval 30 --max-failures 3

package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"
)

type HealthResponse struct {
	Status  string `json:"status"`
	Version string `json:"version"`
	Features struct {
		PDFExtraction    bool `json:"pdf_extraction"`
		AnthropicAI      bool `json:"anthropic_ai"`
		LocalMode        bool `json:"local_mode"`
		DocumentHistory  bool `json:"document_history"`
	} `json:"features"`
	Usage struct {
		TotalRequests    int     `json:"total_api_requests"`
		TotalDocuments   int     `json:"total_documents_processed"`
		TotalJobs        int     `json:"total_extraction_jobs"`
		SuccessfulJobs   int     `json:"successful_jobs"`
		AvgProcessingMs  float64 `json:"avg_processing_time_ms"`
	} `json:"usage"`
}

type CheckResult struct {
	Timestamp   time.Time
	URL         string
	Status      string
	LatencyMs   float64
	HTTPCode    int
	Error       string
	HealthData  *HealthResponse
}

func checkHealth(url string, client *http.Client) CheckResult {
	start := time.Now()
	result := CheckResult{
		Timestamp: start,
		URL:       url,
	}

	resp, err := client.Get(url + "/health")
	result.LatencyMs = float64(time.Since(start).Microseconds()) / 1000.0

	if err != nil {
		result.Status = "unreachable"
		result.Error = err.Error()
		return result
	}
	defer resp.Body.Close()

	result.HTTPCode = resp.StatusCode
	if resp.StatusCode != 200 {
		result.Status = "unhealthy"
		result.Error = fmt.Sprintf("HTTP %d", resp.StatusCode)
		return result
	}

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		result.Status = "read_error"
		result.Error = err.Error()
		return result
	}

	var health HealthResponse
	if err := json.Unmarshal(body, &health); err != nil {
		result.Status = "parse_error"
		result.Error = err.Error()
		return result
	}

	result.HealthData = &health
	result.Status = health.Status
	return result
}

func logResult(r CheckResult, format string) {
	ts := r.Timestamp.Format(time.RFC3339)
	switch format {
	case "json":
		entry := map[string]interface{}{
			"ts":         ts,
			"status":     r.Status,
			"latency_ms": r.LatencyMs,
			"http_code":  r.HTTPCode,
			"url":        r.URL,
		}
		if r.Error != "" {
			entry["error"] = r.Error
		}
		if r.HealthData != nil {
			entry["version"] = r.HealthData.Version
			entry["total_requests"] = r.HealthData.Usage.TotalRequests
			entry["total_documents"] = r.HealthData.Usage.TotalDocuments
		}
		b, _ := json.Marshal(entry)
		fmt.Println(string(b))
	default:
		if r.Error != "" {
			log.Printf("[%s] %-12s | %.1fms | %s | %s", ts, r.Status, r.LatencyMs, r.URL, r.Error)
		} else if r.HealthData != nil {
			log.Printf("[%s] %-12s | %.1fms | v%s | docs:%d jobs:%d",
				ts, r.Status, r.LatencyMs, r.HealthData.Version,
				r.HealthData.Usage.TotalDocuments, r.HealthData.Usage.TotalJobs)
		} else {
			log.Printf("[%s] %-12s | %.1fms | HTTP %d", ts, r.Status, r.LatencyMs, r.HTTPCode)
		}
	}
}

func main() {
	url := flag.String("url", "http://localhost:8000", "Backend base URL")
	interval := flag.Int("interval", 30, "Check interval in seconds")
	maxFailures := flag.Int("max-failures", 5, "Max consecutive failures before exit")
	timeout := flag.Int("timeout", 10, "HTTP request timeout in seconds")
	format := flag.String("format", "text", "Output format: text|json")
	once := flag.Bool("once", false, "Run a single check and exit")
	flag.Parse()

	client := &http.Client{
		Timeout: time.Duration(*timeout) * time.Second,
	}

	log.SetFlags(0)
	log.Printf("Enterprise Document Intelligence Health Monitor")
	log.Printf("Target: %s | Interval: %ds | Max failures: %d", *url, *interval, *maxFailures)

	consecutiveFailures := 0

	doCheck := func() bool {
		result := checkHealth(*url, client)
		logResult(result, *format)
		if result.Status == "ok" {
			consecutiveFailures = 0
			return true
		}
		consecutiveFailures++
		if consecutiveFailures >= *maxFailures {
			log.Printf("ALERT: %d consecutive failures — backend appears down", consecutiveFailures)
			return false
		}
		return true
	}

	if *once {
		result := checkHealth(*url, client)
		logResult(result, *format)
		if result.Status != "ok" {
			os.Exit(1)
		}
		return
	}

	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)

	ticker := time.NewTicker(time.Duration(*interval) * time.Second)
	defer ticker.Stop()

	// Initial check immediately
	if !doCheck() {
		os.Exit(1)
	}

	for {
		select {
		case <-ticker.C:
			if !doCheck() {
				os.Exit(1)
			}
		case sig := <-sigCh:
			log.Printf("Received %s, shutting down", sig)
			return
		}
	}
}
