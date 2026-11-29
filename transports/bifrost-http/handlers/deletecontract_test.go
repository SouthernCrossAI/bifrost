package handlers

import (
	"context"
	"errors"
	"strconv"
	"sync/atomic"
	"testing"
	"time"

	"github.com/maximhq/bifrost/core/schemas"
	"github.com/maximhq/bifrost/framework/configstore"
	configstoreTables "github.com/maximhq/bifrost/framework/configstore/tables"
	"github.com/maximhq/bifrost/framework/livestore"
	"github.com/maximhq/bifrost/framework/livestore/registry"
	"github.com/maximhq/bifrost/framework/modelcatalog"
	"github.com/maximhq/bifrost/transports/v2/bifrost-http/lib"
	"github.com/stretchr/testify/require"
	"github.com/valyala/fasthttp"
	"gorm.io/gorm"
	"gorm.io/gorm/clause"
)

// deleteReadFailures fails a database's reads while armed: left below zero fails every read.
type deleteReadFailures struct {
	left atomic.Int32
}

// install registers the failures on db's query callbacks.
func (f *deleteReadFailures) install(t *testing.T, db *gorm.DB) {
	t.Helper()
	require.NoError(t, db.Callback().Query().Before("gorm:query").Register("test:delete_read_failures", func(tx *gorm.DB) {
		for {
			left := f.left.Load()
			if left == 0 {
				return
			}
			if left < 0 || f.left.CompareAndSwap(left, left-1) {
				break
			}
		}
		_ = tx.AddError(errors.New("sql: database is closed"))
	}))
}

// errDeleteContractStep is the failure a manager with no holders to re-read reports after its
// removal, as a removal whose plugin is not loaded does.
var errDeleteContractStep = errors.New("plugin not loaded")

// deleteContractEnv is a config store and a live store loaded from it, with managers that make
// memory follow a delete the way the server does: what the delete removed is dropped and its
// holders are re-read in one lib.RemoveAfterDelete.
type deleteContractEnv struct {
	config *lib.Config
	store  configstore.ConfigStore
	live   *livestore.Store
	reads  *deleteReadFailures
	// fail makes the manager call fail after the commit: the holder re-read finds the database
	// unreadable, and a call with no holders reports errDeleteContractStep once its removal stands.
	fail bool
	// calls counts manager calls.
	calls int
	// holders are the holders the last manager call was given.
	holders []livestore.Ref
}

// newDeleteContractEnv seeds a fresh config store with seed and loads a live store from it.
func newDeleteContractEnv(t *testing.T, seed func(t *testing.T, ctx context.Context, store configstore.ConfigStore)) *deleteContractEnv {
	t.Helper()
	SetLogger(&mockLogger{})
	lib.SetLogger(&mockLogger{})
	ctx := context.Background()
	store := setupPricingOverrideHandlerStore(t)
	if seed != nil {
		seed(t, ctx, store)
	}
	config := &lib.Config{ConfigStore: store, ClientConfig: &configstore.ClientConfig{}}
	live := liveStoreForTest(t)
	require.NoError(t, config.AttachLiveStore(live))
	require.NoError(t, live.LoadAll(ctx, store.DB()))
	e := &deleteContractEnv{config: config, store: store, live: live, reads: &deleteReadFailures{}}
	e.reads.install(t, store.DB())
	return e
}

// remove is the memory work of every manager call a delete route makes: removed dropped and
// holders re-read in one refresh, with a failure after the commit when fail is set.
func (e *deleteContractEnv) remove(ctx context.Context, removed, holders []livestore.Ref) error {
	e.calls++
	e.holders = holders
	quick := livestore.RetryErrors(1, time.Millisecond)
	if !e.fail {
		return lib.RemoveAfterDelete(ctx, e.live, removed, holders, quick)
	}
	if len(holders) == 0 {
		if err := lib.RemoveAfterDelete(ctx, e.live, removed, nil, quick); err != nil {
			return err
		}
		return &lib.SavedNotAppliedError{Err: errDeleteContractStep}
	}
	e.reads.left.Store(-1)
	defer e.reads.left.Store(0)
	return lib.RemoveAfterDelete(ctx, e.live, removed, holders, quick)
}

// removeRef is the Remove ref of one record.
func removeRef(kind livestore.Kind, id string) []livestore.Ref {
	return []livestore.Ref{{Kind: kind, ID: id}}
}

// removeDeleted is the memory work of a manager given a delete's whole result: the deleted record
// and the rows the result names as removed are dropped, and its holders re-read, in one refresh.
func (e *deleteContractEnv) removeDeleted(ctx context.Context, kind livestore.Kind, id string, deleted schemas.DeleteResult) error {
	removed, holders := lib.DeleteResultRefs(deleted)
	return e.remove(ctx, append(removeRef(kind, id), removed...), holders)
}

// deleteContractGovernance is the governance manager of the delete routes.
type deleteContractGovernance struct {
	pricingOverrideTestGovernanceManager
	e *deleteContractEnv
}

// RemoveVirtualKey drops the key with the rows its delete removed and re-reads its holders.
func (g deleteContractGovernance) RemoveVirtualKey(ctx context.Context, id string, deleted schemas.DeleteResult) error {
	return g.e.removeDeleted(ctx, livestore.KindVirtualKey, id, deleted)
}

// RemoveTeam drops the team with the rows its delete removed and re-reads its holders.
func (g deleteContractGovernance) RemoveTeam(ctx context.Context, id string, deleted schemas.DeleteResult) error {
	return g.e.removeDeleted(ctx, livestore.KindTeam, id, deleted)
}

// RemoveCustomer drops the customer with the rows its delete removed and re-reads its holders.
func (g deleteContractGovernance) RemoveCustomer(ctx context.Context, id string, deleted schemas.DeleteResult) error {
	return g.e.removeDeleted(ctx, livestore.KindCustomer, id, deleted)
}

// RemoveModelConfig drops the model config.
func (g deleteContractGovernance) RemoveModelConfig(ctx context.Context, id string) error {
	return g.e.remove(ctx, removeRef(livestore.KindModelConfig, id), nil)
}

// DeletePricingOverride drops the pricing override.
func (g deleteContractGovernance) DeletePricingOverride(ctx context.Context, id string) error {
	return g.e.remove(ctx, removeRef(livestore.KindPricingOverride, id), nil)
}

// RemoveVirtualMCP drops the Virtual MCP and re-reads its holders.
func (g deleteContractGovernance) RemoveVirtualMCP(ctx context.Context, id uint, holders []livestore.Ref) error {
	return g.e.remove(ctx, removeRef(livestore.KindVirtualMCP, registry.VirtualMCPKey(id)), holders)
}

// deleteContractMCP is the MCP manager of the MCP client delete route.
type deleteContractMCP struct {
	MCPManager
	e *deleteContractEnv
}

// RemoveMCPClient drops the client and re-reads its holders.
func (m deleteContractMCP) RemoveMCPClient(ctx context.Context, id string, holders []livestore.Ref) error {
	return m.e.remove(ctx, removeRef(livestore.KindMCPClient, id), holders)
}

// deleteContractProviders is the provider manager of the provider and provider key delete routes.
type deleteContractProviders struct {
	ProviderManager
	e *deleteContractEnv
}

// RemoveProvider drops the provider with the rows its delete removed and re-reads its holders.
func (p deleteContractProviders) RemoveProvider(ctx context.Context, provider schemas.ModelProvider, deleted schemas.DeleteResult) error {
	return p.e.removeDeleted(ctx, livestore.KindProvider, string(provider), deleted)
}

// OnKeyDeleted records the holders it is given; the key's memory work is the config's.
func (p deleteContractProviders) OnKeyDeleted(_ context.Context, _ schemas.ModelProvider, _ string, holders []livestore.Ref) error {
	p.e.calls++
	p.e.holders = holders
	return nil
}

// deleteContractRouting is the routing manager of the routing rule and model router delete routes.
type deleteContractRouting struct {
	RoutingManager
	e *deleteContractEnv
}

// RemoveRoutingRule drops the rule.
func (r deleteContractRouting) RemoveRoutingRule(ctx context.Context, id string) error {
	return r.e.remove(ctx, removeRef(livestore.KindRoutingRule, id), nil)
}

// RemoveModelRouter drops the router.
func (r deleteContractRouting) RemoveModelRouter(ctx context.Context, id string) error {
	return r.e.remove(ctx, removeRef(livestore.KindModelRouter, id), nil)
}

// deleteContractWebhooks is the webhook manager of the webhook delete route.
type deleteContractWebhooks struct {
	WebhookEndpointManager
	e *deleteContractEnv
}

// RemoveWebhookEndpoint drops the endpoint.
func (w deleteContractWebhooks) RemoveWebhookEndpoint(ctx context.Context, id string) error {
	return w.e.remove(ctx, removeRef(livestore.KindWebhookEndpoint, id), nil)
}

// deleteContractPrompts is the prompt manager of the folder and prompt version delete routes.
type deleteContractPrompts struct {
	e *deleteContractEnv
}

// RefreshPrompts drops the prompts a folder delete removed.
func (p deleteContractPrompts) RefreshPrompts(ctx context.Context, promptIDs []string, removed bool, _ ...livestore.RefreshOption) error {
	refs := make([]livestore.Ref, 0, len(promptIDs))
	for _, id := range promptIDs {
		refs = append(refs, livestore.Ref{Kind: livestore.KindPrompt, ID: id})
	}
	if !removed {
		return p.e.remove(ctx, nil, refs)
	}
	return p.e.remove(ctx, refs, nil)
}

// RemovePromptVersion drops the version and re-reads its holders.
func (p deleteContractPrompts) RemovePromptVersion(ctx context.Context, id uint, holders []livestore.Ref) error {
	return p.e.remove(ctx, removeRef(livestore.KindPromptVersion, registry.NumericID(id)), holders)
}

// seedVirtualKey commits a virtual key under the given team and customer, either of which may be
// empty.
func seedVirtualKey(t *testing.T, ctx context.Context, store configstore.ConfigStore, id, teamID, customerID string) {
	t.Helper()
	vk := &configstoreTables.TableVirtualKey{ID: id, Name: id, Value: *schemas.NewSecretVar("sk-bf-" + id), IsActive: schemas.Ptr(true)}
	if teamID != "" {
		vk.TeamID = &teamID
	}
	if customerID != "" {
		vk.CustomerID = &customerID
	}
	require.NoError(t, store.CreateVirtualKey(ctx, vk))
}

// deleteContractVirtualMCPID is the ID the Virtual MCP rows are seeded under.
const deleteContractVirtualMCPID = 7

// deleteContractRoute is one delete route checked by TestDeleteRoutesFollowTheDeleteRule.
type deleteContractRoute struct {
	name  string
	noun  string // the change SendReloadFailure names
	event string // the audit event the delete records
	// seed commits the row the route deletes and its holders, before the live store loads.
	seed func(t *testing.T, ctx context.Context, store configstore.ConfigStore)
	// call runs the route against the seeded row.
	call func(t *testing.T, e *deleteContractEnv, ctx *fasthttp.RequestCtx)
	// held reports whether memory holds the deleted record.
	held func(e *deleteContractEnv) bool
	// stored reports whether the database still holds the deleted row.
	stored func(t *testing.T, e *deleteContractEnv) bool
	// drop deletes the row from the database alone, as a delete elsewhere does.
	drop func(t *testing.T, e *deleteContractEnv)
	// armAfterCommit, when set, arms e.reads once the route's delete has committed, for a route
	// whose holder re-read runs outside its manager call; the manager then does not fail.
	armAfterCommit func(t *testing.T, e *deleteContractEnv)
}

// deleteContractRoutes lists every delete route the rule covers that a handler test can drive
// with these managers.
func deleteContractRoutes() []deleteContractRoute {
	governance := func(e *deleteContractEnv) *GovernanceHandler {
		return &GovernanceHandler{configStore: e.store, manager: deleteContractGovernance{e: e}}
	}
	routing := func(e *deleteContractEnv) *RoutingHandler {
		return &RoutingHandler{configStore: e.store, manager: deleteContractRouting{e: e}}
	}
	exists := func(err error) bool { return err == nil }
	return []deleteContractRoute{
		{
			name: "virtual key", noun: "Virtual key deleted", event: "virtual_key.deleted",
			seed: func(t *testing.T, ctx context.Context, store configstore.ConfigStore) {
				seedVirtualKey(t, ctx, store, "vk-del", "", "")
			},
			call: func(t *testing.T, e *deleteContractEnv, ctx *fasthttp.RequestCtx) {
				ctx.SetUserValue("vk_id", "vk-del")
				governance(e).deleteVirtualKey(ctx)
			},
			held: func(e *deleteContractEnv) bool { _, ok := e.live.Collections.VirtualKeys.Get("vk-del"); return ok },
			stored: func(t *testing.T, e *deleteContractEnv) bool {
				_, err := e.store.GetVirtualKey(context.Background(), "vk-del")
				return exists(err)
			},
			drop: func(t *testing.T, e *deleteContractEnv) {
				_, err := e.store.DeleteVirtualKey(context.Background(), "vk-del")
				require.NoError(t, err)
			},
		},
		{
			name: "team", noun: "Team deleted", event: "team.deleted",
			seed: func(t *testing.T, ctx context.Context, store configstore.ConfigStore) {
				require.NoError(t, store.CreateTeam(ctx, &configstoreTables.TableTeam{ID: "team-del", Name: "Deleted team"}))
				seedVirtualKey(t, ctx, store, "vk-team", "team-del", "")
			},
			call: func(t *testing.T, e *deleteContractEnv, ctx *fasthttp.RequestCtx) {
				ctx.SetUserValue("team_id", "team-del")
				governance(e).deleteTeam(ctx)
			},
			held: func(e *deleteContractEnv) bool { _, ok := e.live.Collections.Teams.Get("team-del"); return ok },
			stored: func(t *testing.T, e *deleteContractEnv) bool {
				_, err := e.store.GetTeam(context.Background(), "team-del")
				return exists(err)
			},
			drop: func(t *testing.T, e *deleteContractEnv) {
				_, err := e.store.DeleteTeam(context.Background(), "team-del")
				require.NoError(t, err)
			},
		},
		{
			name: "customer", noun: "Customer deleted", event: "customer.deleted",
			seed: func(t *testing.T, ctx context.Context, store configstore.ConfigStore) {
				require.NoError(t, store.CreateCustomer(ctx, &configstoreTables.TableCustomer{ID: "cust-del", Name: "Deleted customer"}))
				customerID := "cust-del"
				require.NoError(t, store.CreateTeam(ctx, &configstoreTables.TableTeam{ID: "team-cust", Name: "Customer team", CustomerID: &customerID}))
				seedVirtualKey(t, ctx, store, "vk-cust", "", "cust-del")
			},
			call: func(t *testing.T, e *deleteContractEnv, ctx *fasthttp.RequestCtx) {
				ctx.SetUserValue("customer_id", "cust-del")
				governance(e).deleteCustomer(ctx)
			},
			held: func(e *deleteContractEnv) bool { _, ok := e.live.Collections.Customers.Get("cust-del"); return ok },
			stored: func(t *testing.T, e *deleteContractEnv) bool {
				_, err := e.store.GetCustomer(context.Background(), "cust-del")
				return exists(err)
			},
			drop: func(t *testing.T, e *deleteContractEnv) {
				_, err := e.store.DeleteCustomer(context.Background(), "cust-del")
				require.NoError(t, err)
			},
		},
		{
			name: "model config", noun: "Model config deleted", event: "model_config.deleted",
			seed: func(t *testing.T, ctx context.Context, store configstore.ConfigStore) {
				require.NoError(t, store.CreateModelConfig(ctx, &configstoreTables.TableModelConfig{ID: "mc-del", ModelName: "gpt-4o"}))
			},
			call: func(t *testing.T, e *deleteContractEnv, ctx *fasthttp.RequestCtx) {
				ctx.SetUserValue("mc_id", "mc-del")
				governance(e).deleteModelConfig(ctx)
			},
			held: func(e *deleteContractEnv) bool { _, ok := e.live.Collections.ModelConfigs.Get("mc-del"); return ok },
			stored: func(t *testing.T, e *deleteContractEnv) bool {
				_, err := e.store.GetModelConfigByID(context.Background(), "mc-del")
				return exists(err)
			},
			drop: func(t *testing.T, e *deleteContractEnv) {
				require.NoError(t, e.store.DeleteModelConfig(context.Background(), "mc-del"))
			},
		},
		{
			name: "provider governance", noun: "Provider governance deleted", event: "provider_governance.deleted",
			seed: func(t *testing.T, ctx context.Context, store configstore.ConfigStore) {
				require.NoError(t, store.AddProvider(ctx, schemas.OpenAI, configstore.ProviderConfig{}))
				require.NoError(t, store.CreateModelConfig(ctx, &configstoreTables.TableModelConfig{ID: "mc-provider", ModelName: configstoreTables.ModelConfigAllModels, Provider: schemas.Ptr("openai")}))
			},
			call: func(t *testing.T, e *deleteContractEnv, ctx *fasthttp.RequestCtx) {
				ctx.SetUserValue("provider_name", "openai")
				governance(e).deleteProviderGovernance(ctx)
			},
			held: func(e *deleteContractEnv) bool {
				_, ok := e.live.Collections.ModelConfigs.Get("mc-provider")
				return ok
			},
			stored: func(t *testing.T, e *deleteContractEnv) bool {
				_, err := e.store.GetModelConfigByID(context.Background(), "mc-provider")
				return exists(err)
			},
			drop: func(t *testing.T, e *deleteContractEnv) {
				require.NoError(t, e.store.DeleteModelConfig(context.Background(), "mc-provider"))
			},
		},
		{
			name: "pricing override", noun: "Pricing override deleted", event: "pricing_override.deleted",
			seed: func(t *testing.T, ctx context.Context, store configstore.ConfigStore) {
				now := time.Now().UTC()
				require.NoError(t, store.CreatePricingOverride(ctx, &configstoreTables.TablePricingOverride{
					ID: "override-del", Name: "Deleted override", ScopeKind: string(modelcatalog.ScopeKindGlobal),
					MatchType: string(modelcatalog.MatchTypeExact), Pattern: "gpt-4.1", CreatedAt: now, UpdatedAt: now,
					PricingPatchJSON: `{"input_cost_per_token":1}`, RequestTypes: []schemas.RequestType{schemas.ChatCompletionRequest},
				}))
			},
			call: func(t *testing.T, e *deleteContractEnv, ctx *fasthttp.RequestCtx) {
				ctx.SetUserValue("id", "override-del")
				governance(e).deletePricingOverride(ctx)
			},
			held: func(e *deleteContractEnv) bool {
				_, ok := e.live.Collections.PricingOverrides.Get("override-del")
				return ok
			},
			stored: func(t *testing.T, e *deleteContractEnv) bool {
				_, err := e.store.GetPricingOverrideByID(context.Background(), "override-del")
				return exists(err)
			},
			drop: func(t *testing.T, e *deleteContractEnv) {
				require.NoError(t, e.store.DeletePricingOverride(context.Background(), "override-del"))
			},
		},
		{
			name: "routing rule", noun: "Routing rule deleted", event: "routing_rule.deleted",
			seed: func(t *testing.T, ctx context.Context, store configstore.ConfigStore) {
				require.NoError(t, store.CreateRoutingRule(ctx, &configstoreTables.TableRoutingRule{
					ID: "rule-del", Name: "Deleted rule", Enabled: schemas.Ptr(true), CelExpression: "true", Scope: "global",
					Targets: []configstoreTables.TableRoutingTarget{{Provider: schemas.Ptr("openai"), Weight: 1}},
				}))
			},
			call: func(t *testing.T, e *deleteContractEnv, ctx *fasthttp.RequestCtx) {
				ctx.SetUserValue("rule_id", "rule-del")
				routing(e).deleteRoutingRule(ctx)
			},
			held: func(e *deleteContractEnv) bool { _, ok := e.live.Collections.RoutingRules.Get("rule-del"); return ok },
			stored: func(t *testing.T, e *deleteContractEnv) bool {
				_, err := e.store.GetRoutingRule(context.Background(), "rule-del")
				return exists(err)
			},
			drop: func(t *testing.T, e *deleteContractEnv) {
				require.NoError(t, e.store.DeleteRoutingRule(context.Background(), "rule-del"))
			},
		},
		{
			name: "model router", noun: "Model router deleted", event: "model_router.deleted",
			seed: func(t *testing.T, ctx context.Context, store configstore.ConfigStore) {
				require.NoError(t, store.CreateModelRouter(ctx, &configstore.ModelRouter{ID: "router-del", Name: "Deleted router", ComplexityAnalyzerConfig: configstore.ComplexityAnalyzerConfig{
					TierBoundaries: configstore.ComplexityTierBoundaries{SimpleMedium: 0.10, MediumComplex: 0.30},
					Keywords: configstore.ComplexityEditableKeywordConfig{
						SimpleKeywords: []string{"hello"}, MediumKeywords: []string{"api"}, ComplexKeywords: []string{"tradeoffs"},
					},
				}}))
			},
			call: func(t *testing.T, e *deleteContractEnv, ctx *fasthttp.RequestCtx) {
				ctx.SetUserValue("router_id", "router-del")
				routing(e).deleteModelRouter(ctx)
			},
			held: func(e *deleteContractEnv) bool { _, ok := e.live.Collections.ModelRouters.Get("router-del"); return ok },
			stored: func(t *testing.T, e *deleteContractEnv) bool {
				_, err := e.store.GetModelRouter(context.Background(), "router-del")
				return exists(err)
			},
			drop: func(t *testing.T, e *deleteContractEnv) {
				require.NoError(t, e.store.DeleteModelRouter(context.Background(), "router-del"))
			},
		},
		{
			name: "webhook", noun: "Webhook deleted", event: "webhook.deleted",
			seed: func(t *testing.T, ctx context.Context, store configstore.ConfigStore) {
				require.NoError(t, store.CreateWebhookEndpoint(ctx, &configstoreTables.TableWebhookEndpoint{
					ID: "hook-del", Name: "Deleted hook", URL: "https://hooks.example/endpoint",
					Secret: schemas.NewSecretVar("whsec-test"),
				}))
			},
			call: func(t *testing.T, e *deleteContractEnv, ctx *fasthttp.RequestCtx) {
				ctx.SetUserValue("id", "hook-del")
				(&WebhookHandler{store: e.config, manager: deleteContractWebhooks{e: e}}).deleteWebhookEndpoint(ctx)
			},
			held: func(e *deleteContractEnv) bool {
				_, ok := e.live.Collections.WebhookEndpoints.Get("hook-del")
				return ok
			},
			stored: func(t *testing.T, e *deleteContractEnv) bool {
				_, err := e.store.GetWebhookEndpointByID(context.Background(), "hook-del")
				return exists(err)
			},
			drop: func(t *testing.T, e *deleteContractEnv) {
				require.NoError(t, e.store.DeleteWebhookEndpoint(context.Background(), "hook-del"))
			},
		},
		{
			name: "virtual MCP", noun: "Virtual MCP deleted", event: "virtual_mcp.deleted",
			seed: func(t *testing.T, ctx context.Context, store configstore.ConfigStore) {
				require.NoError(t, store.CreateVirtualMCP(ctx, &configstoreTables.TableVirtualMCP{ID: deleteContractVirtualMCPID, Name: "research", Enabled: true}))
				seedVirtualKey(t, ctx, store, "vk-vmcp", "", "")
				require.NoError(t, store.AttachVirtualMCPToVirtualKey(ctx, deleteContractVirtualMCPID, "vk-vmcp"))
			},
			call: func(t *testing.T, e *deleteContractEnv, ctx *fasthttp.RequestCtx) {
				ctx.SetUserValue("id", strconv.Itoa(deleteContractVirtualMCPID))
				(&VirtualMCPHandler{store: e.config, governanceManager: deleteContractGovernance{e: e}, logger: &mockLogger{}}).deleteVirtualMCP(ctx)
			},
			held: func(e *deleteContractEnv) bool {
				_, ok := e.live.Collections.VirtualMCPs.Get(registry.VirtualMCPKey(deleteContractVirtualMCPID))
				return ok
			},
			stored: func(t *testing.T, e *deleteContractEnv) bool {
				_, err := e.store.GetVirtualMCPByID(context.Background(), deleteContractVirtualMCPID)
				return exists(err)
			},
			drop: func(t *testing.T, e *deleteContractEnv) {
				_, err := e.store.DeleteVirtualMCP(context.Background(), deleteContractVirtualMCPID)
				require.NoError(t, err)
			},
		},
		{
			name: "MCP client", noun: "MCP client deleted", event: "mcp_client.deleted",
			seed: func(t *testing.T, ctx context.Context, store configstore.ConfigStore) {
				require.NoError(t, store.CreateMCPClientConfig(ctx, &schemas.MCPClientConfig{
					ID: "mcp-del", Name: "deleted_client", ConnectionType: schemas.MCPConnectionTypeHTTP,
					ConnectionString: schemas.NewSecretVar("https://example.invalid/mcp"),
				}))
				row, err := store.GetMCPClientByID(ctx, "mcp-del")
				require.NoError(t, err)
				seedVirtualKey(t, ctx, store, "vk-mcp", "", "")
				require.NoError(t, store.CreateVirtualKeyMCPConfig(ctx, &configstoreTables.TableVirtualKeyMCPConfig{VirtualKeyID: "vk-mcp", MCPClientID: row.ID, ToolsToExecute: []string{"*"}}))
			},
			call: func(t *testing.T, e *deleteContractEnv, ctx *fasthttp.RequestCtx) {
				ctx.SetUserValue("id", "mcp-del")
				(&MCPHandler{store: e.config, manager: deleteContractMCP{e: e}, governanceManager: deleteContractGovernance{e: e}}).deleteMCPClient(ctx)
			},
			held: func(e *deleteContractEnv) bool { _, ok := e.live.Collections.MCPClients.Get("mcp-del"); return ok },
			stored: func(t *testing.T, e *deleteContractEnv) bool {
				_, err := e.store.GetMCPClientByID(context.Background(), "mcp-del")
				return exists(err)
			},
			drop: func(t *testing.T, e *deleteContractEnv) {
				_, err := e.store.DeleteMCPClientConfig(context.Background(), "mcp-del")
				require.NoError(t, err)
			},
		},
		{
			name: "provider", noun: "Provider deleted", event: "provider.deleted",
			seed: func(t *testing.T, ctx context.Context, store configstore.ConfigStore) {
				require.NoError(t, store.AddProvider(ctx, schemas.OpenAI, configstore.ProviderConfig{}))
				seedVirtualKey(t, ctx, store, "vk-provider", "", "")
				require.NoError(t, store.CreateVirtualKeyProviderConfig(ctx, &configstoreTables.TableVirtualKeyProviderConfig{VirtualKeyID: "vk-provider", Provider: "openai"}))
				require.NoError(t, store.CreateModelConfig(ctx, &configstoreTables.TableModelConfig{ID: "mc-openai", ModelName: "gpt-4o", Provider: schemas.Ptr("openai")}))
			},
			call: func(t *testing.T, e *deleteContractEnv, ctx *fasthttp.RequestCtx) {
				ctx.SetUserValue("provider", "openai")
				(&ProviderHandler{config: e.config, manager: deleteContractProviders{e: e}}).deleteProvider(ctx)
			},
			held: func(e *deleteContractEnv) bool {
				_, provider := e.live.Collections.Providers.Get("openai")
				_, modelConfig := e.live.Collections.ModelConfigs.Get("mc-openai")
				return provider || modelConfig
			},
			stored: func(t *testing.T, e *deleteContractEnv) bool {
				_, err := e.store.GetProvider(context.Background(), schemas.OpenAI)
				return exists(err)
			},
			drop: func(t *testing.T, e *deleteContractEnv) {
				_, err := e.store.DeleteProvider(context.Background(), schemas.OpenAI)
				require.NoError(t, err)
			},
		},
		{
			name: "provider key", noun: "Provider key deleted", event: "provider_key.deleted",
			seed: func(t *testing.T, ctx context.Context, store configstore.ConfigStore) {
				require.NoError(t, store.AddProvider(ctx, schemas.OpenAI, configstore.ProviderConfig{}))
				for _, id := range []string{"k-del", "k-kept"} {
					require.NoError(t, store.CreateProviderKey(ctx, schemas.OpenAI, schemas.Key{ID: id, Name: id, Value: *schemas.NewSecretVar("sk-" + id), Models: schemas.WhiteList{"*"}, Weight: 1}))
				}
				seedVirtualKey(t, ctx, store, "vk-key", "", "")
				db := store.DB()
				var key configstoreTables.TableKey
				require.NoError(t, db.Where("key_id = ?", "k-del").First(&key).Error)
				pc := configstoreTables.TableVirtualKeyProviderConfig{VirtualKeyID: "vk-key", Provider: "openai"}
				require.NoError(t, db.Omit(clause.Associations).Create(&pc).Error)
				require.NoError(t, db.Omit(clause.Associations).Create(&configstoreTables.TableVirtualKeyProviderConfigKey{TableVirtualKeyProviderConfigID: pc.ID, TableKeyID: key.ID}).Error)
			},
			call: func(t *testing.T, e *deleteContractEnv, ctx *fasthttp.RequestCtx) {
				ctx.SetUserValue("provider", "openai")
				ctx.SetUserValue("key_id", "k-del")
				attachBifrostClient(t, e.config)
				(&ProviderHandler{config: e.config, manager: deleteContractProviders{e: e}}).deleteProviderKey(ctx)
			},
			held: func(e *deleteContractEnv) bool { _, ok := e.live.Collections.ProviderKeys.Get("k-del"); return ok },
			stored: func(t *testing.T, e *deleteContractEnv) bool {
				var n int64
				require.NoError(t, e.store.DB().Model(&configstoreTables.TableKey{}).Where("key_id = ?", "k-del").Count(&n).Error)
				return n > 0
			},
			drop: func(t *testing.T, e *deleteContractEnv) {
				_, err := e.store.DeleteProviderKey(context.Background(), schemas.OpenAI, "k-del")
				require.NoError(t, err)
			},
			armAfterCommit: func(t *testing.T, e *deleteContractEnv) {
				require.NoError(t, e.store.DB().Callback().Delete().After("gorm:delete").Register("test:arm_after_key_delete", func(tx *gorm.DB) {
					if tx.Statement.Table == (configstoreTables.TableKey{}).TableName() {
						e.reads.left.Store(-1)
					}
				}))
			},
		},
		{
			name: "prompt folder", noun: "Folder deleted", event: "prompt_folder.deleted",
			seed: func(t *testing.T, ctx context.Context, store configstore.ConfigStore) {
				require.NoError(t, store.CreateFolder(ctx, &configstoreTables.TableFolder{ID: "folder-del", Name: "Deleted folder"}))
				require.NoError(t, store.CreatePrompt(ctx, &configstoreTables.TablePrompt{ID: "prompt-in-folder", Name: "In folder", FolderID: schemas.Ptr("folder-del")}))
			},
			call: func(t *testing.T, e *deleteContractEnv, ctx *fasthttp.RequestCtx) {
				ctx.SetUserValue("id", "folder-del")
				(&PromptsHandler{store: e.store, manager: deleteContractPrompts{e: e}}).deleteFolder(ctx)
			},
			held: func(e *deleteContractEnv) bool {
				_, ok := e.live.Collections.Prompts.Get("prompt-in-folder")
				return ok
			},
			stored: func(t *testing.T, e *deleteContractEnv) bool {
				_, err := e.store.GetFolderByID(context.Background(), "folder-del")
				return exists(err)
			},
			drop: func(t *testing.T, e *deleteContractEnv) {
				_, err := e.store.DeleteFolder(context.Background(), "folder-del")
				require.NoError(t, err)
			},
		},
		{
			name: "prompt version", noun: "Prompt version deleted", event: "prompt_version.deleted",
			seed: func(t *testing.T, ctx context.Context, store configstore.ConfigStore) {
				require.NoError(t, store.CreatePrompt(ctx, &configstoreTables.TablePrompt{ID: "prompt-versions", Name: "Versions"}))
				for i := 0; i < 2; i++ {
					require.NoError(t, store.CreatePromptVersion(ctx, &configstoreTables.TablePromptVersion{PromptID: "prompt-versions", Messages: []configstoreTables.TablePromptVersionMessage{{Message: []byte(`{"role":"system","content":"hi"}`)}}}))
				}
			},
			call: func(t *testing.T, e *deleteContractEnv, ctx *fasthttp.RequestCtx) {
				ctx.SetUserValue("id", "2")
				(&PromptsHandler{store: e.store, manager: deleteContractPrompts{e: e}}).deleteVersion(ctx)
			},
			held: func(e *deleteContractEnv) bool {
				_, ok := e.live.Collections.PromptVersions.Get(registry.NumericID(2))
				return ok
			},
			stored: func(t *testing.T, e *deleteContractEnv) bool {
				_, err := e.store.GetPromptVersionByID(context.Background(), 2)
				return exists(err)
			},
			drop: func(t *testing.T, e *deleteContractEnv) {
				_, err := e.store.DeletePromptVersion(context.Background(), 2)
				require.NoError(t, err)
			},
		},
	}
}

// TestDeleteRoutesFollowTheDeleteRule checks every delete route against the delete rule: when the
// re-read of the deleted row's holders fails after the delete committed, the route answers the
// saved-but-not-loaded 500, the row stays deleted, the deleted record is gone from memory and the
// delete is recorded; when the row is already gone from the database, the route answers 404,
// makes no manager call, records nothing and leaves memory as it is.
func TestDeleteRoutesFollowTheDeleteRule(t *testing.T) {
	for _, route := range deleteContractRoutes() {
		t.Run(route.name+"/a failed re-read after the commit", func(t *testing.T) {
			e := newDeleteContractEnv(t, route.seed)
			require.True(t, route.held(e), "memory holds the record before the delete")
			if route.armAfterCommit != nil {
				route.armAfterCommit(t, e)
			} else {
				e.fail = true
			}
			ctx := newTestRequestCtx("")
			route.call(t, e, ctx)
			e.reads.left.Store(0)

			requireSavedNotLoaded(t, ctx, route.noun)
			requireSingleAuditChange(t, ctx, route.event)
			require.False(t, route.stored(t, e), "the delete stays")
			require.False(t, route.held(e), "the record is removed whatever the re-read returned")
		})
		t.Run(route.name+"/a row already gone", func(t *testing.T) {
			e := newDeleteContractEnv(t, route.seed)
			route.drop(t, e)
			ctx := newTestRequestCtx("")
			route.call(t, e, ctx)

			requireStatus(t, ctx, fasthttp.StatusNotFound)
			require.Empty(t, liveAuditChanges(ctx), "nothing was deleted, so nothing is recorded")
			require.Zero(t, e.calls, "memory is not asked to follow a delete that did not happen")
			require.True(t, route.held(e), "memory is left as it is")
		})
	}
}

// TestDeleteRoutesRereadTheHoldersTheirTransactionFound checks that a delete route re-reads the
// holders its own transaction found: a key written to name the team inside the team delete's
// transaction, which memory never held and no read before the delete could see, is in memory
// after the delete, with the team cleared.
func TestDeleteRoutesRereadTheHoldersTheirTransactionFound(t *testing.T) {
	e := newDeleteContractEnv(t, func(t *testing.T, ctx context.Context, store configstore.ConfigStore) {
		require.NoError(t, store.CreateTeam(ctx, &configstoreTables.TableTeam{ID: "team-late", Name: "Late team"}))
	})
	var written atomic.Bool
	require.NoError(t, e.store.DB().Callback().Query().Before("gorm:query").Register("test:holder_inside_delete", func(tx *gorm.DB) {
		if _, inTx := tx.Statement.ConnPool.(gorm.TxCommitter); !inTx || tx.Statement.Table != (configstoreTables.TableTeam{}).TableName() || !written.CompareAndSwap(false, true) {
			return
		}
		teamID := "team-late"
		vk := configstoreTables.TableVirtualKey{ID: "vk-late", Name: "vk-late", Value: *schemas.NewSecretVar("sk-bf-vk-late"), IsActive: schemas.Ptr(true), TeamID: &teamID}
		if err := tx.Session(&gorm.Session{NewDB: true}).Omit(clause.Associations).Create(&vk).Error; err != nil {
			_ = tx.AddError(err)
		}
	}))
	_, held := e.live.Collections.VirtualKeys.Get("vk-late")
	require.False(t, held)

	ctx := newTestRequestCtx("")
	ctx.SetUserValue("team_id", "team-late")
	(&GovernanceHandler{configStore: e.store, manager: deleteContractGovernance{e: e}}).deleteTeam(ctx)

	requireStatus(t, ctx, fasthttp.StatusOK)
	require.True(t, written.Load(), "the key was written inside the delete's transaction")
	require.Equal(t, []livestore.Ref{{Kind: livestore.KindVirtualKey, ID: "vk-late"}}, e.holders, "the holders are the ones the transaction found")
	vk, held := e.live.Collections.VirtualKeys.Get("vk-late")
	require.True(t, held, "the holder the transaction found is re-read")
	require.Empty(t, vk.TeamID, "the re-read key no longer names the deleted team")
}

// removedRowStore names one more removed row in every virtual key, team and customer delete's
// result, as a store wrapping those deletes names the rows its own part of the transaction removed.
type removedRowStore struct {
	configstore.ConfigStore
	extra schemas.RecordRef
}

// withExtra adds extra to a committed delete's removed rows.
func (s removedRowStore) withExtra(result schemas.DeleteResult, err error) (schemas.DeleteResult, error) {
	if err != nil {
		return result, err
	}
	result.Removed = append(result.Removed, s.extra)
	return result, nil
}

// DeleteVirtualKey deletes the key and names extra among the removed rows.
func (s removedRowStore) DeleteVirtualKey(ctx context.Context, id string, tx ...*gorm.DB) (schemas.DeleteResult, error) {
	return s.withExtra(s.ConfigStore.DeleteVirtualKey(ctx, id, tx...))
}

// DeleteTeam deletes the team and names extra among the removed rows.
func (s removedRowStore) DeleteTeam(ctx context.Context, id string, tx ...*gorm.DB) (schemas.DeleteResult, error) {
	return s.withExtra(s.ConfigStore.DeleteTeam(ctx, id, tx...))
}

// DeleteCustomer deletes the customer and names extra among the removed rows.
func (s removedRowStore) DeleteCustomer(ctx context.Context, id string, tx ...*gorm.DB) (schemas.DeleteResult, error) {
	return s.withExtra(s.ConfigStore.DeleteCustomer(ctx, id, tx...))
}

// TestDeleteRoutesHandTheirManagerTheWholeDeleteResult checks that the virtual key, team and
// customer delete routes give their manager the delete's result whole, so a row the store names as
// removed leaves memory with the deleted record: the named model config's row stays in the
// database, so only its removal by ID, never a re-read, can take its record out.
func TestDeleteRoutesHandTheirManagerTheWholeDeleteResult(t *testing.T) {
	wholeResult := map[string]bool{"virtual key": true, "team": true, "customer": true}
	for _, route := range deleteContractRoutes() {
		if !wholeResult[route.name] {
			continue
		}
		t.Run(route.name, func(t *testing.T) {
			e := newDeleteContractEnv(t, func(t *testing.T, ctx context.Context, store configstore.ConfigStore) {
				route.seed(t, ctx, store)
				require.NoError(t, store.CreateModelConfig(ctx, &configstoreTables.TableModelConfig{ID: "mc-named", ModelName: "gpt-4o", Scope: configstoreTables.ModelConfigScopeGlobal}))
			})
			e.store = removedRowStore{ConfigStore: e.store, extra: schemas.RecordRef{Kind: configstore.RecordKindModelConfig, ID: "mc-named"}}
			_, held := e.live.Collections.ModelConfigs.Get("mc-named")
			require.True(t, held, "memory holds the model config before the delete")

			ctx := newTestRequestCtx("")
			route.call(t, e, ctx)

			requireStatus(t, ctx, fasthttp.StatusOK)
			require.False(t, route.held(e), "the deleted record is gone")
			_, held = e.live.Collections.ModelConfigs.Get("mc-named")
			require.False(t, held, "the row the delete's result names as removed leaves memory")
		})
	}
}
