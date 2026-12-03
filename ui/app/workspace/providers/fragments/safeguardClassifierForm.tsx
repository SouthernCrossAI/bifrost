import { ClassifierFields, completeClassifier } from "@/components/classifierFields";
import { Button } from "@/components/ui/button";
import { getErrorMessage, setProviderFormDirtyState, useAppDispatch } from "@/lib/store";
import { useUpdateProviderMutation } from "@/lib/store/apis/providersApi";
import type { ModelProvider } from "@/lib/types/config";
import { RbacOperation, RbacResource, useRbac } from "@enterprise/lib";
import { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { toast } from "sonner";
import { buildProviderUpdatePayload } from "../views/utils";

export function SafeguardClassifierForm({ provider }: { provider: ModelProvider }) {
	const { t } = useTranslation("common");
	const [value, setValue] = useState(provider.safeguards_classifier ?? null);
	useEffect(() => setValue(provider.safeguards_classifier ?? null), [provider.safeguards_classifier]);
	const dirty = JSON.stringify(value) !== JSON.stringify(provider.safeguards_classifier ?? null);
	const dispatch = useAppDispatch();
	useEffect(() => {
		dispatch(setProviderFormDirtyState(dirty));
		return () => {
			dispatch(setProviderFormDirtyState(false));
		};
	}, [dispatch, dirty]);
	const [save, { isLoading }] = useUpdateProviderMutation();
	const editable = useRbac(RbacResource.ModelProvider, RbacOperation.Update);
	return (
		<div className="space-y-6 px-4 md:px-6">
			<ClassifierFields id="provider-safeguards" value={value} disabled={!editable} onChange={setValue} />
			<Button
				data-testid="provider-safeguards-save"
				disabled={isLoading || !editable || !completeClassifier(value) || !dirty}
				onClick={async () => {
					try {
						await save(
							buildProviderUpdatePayload(provider, {
								safeguards_classifier: value,
							}),
						).unwrap();
					} catch (error) {
						toast.error(getErrorMessage(error));
					}
				}}
			>
				{t("save")}
			</Button>
		</div>
	);
}
